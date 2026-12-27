"""Candidate generators, the lease manager, the conflict predicates and the controllers.

Every controller (rule-based or language-model) chooses from the same candidate lists, so the
architectures differ only in who decides and what they can see:

  arch        decides            sees                          enforcement
  ---------   ----------------   ---------------------------   ---------------------------
  rules       fixed thresholds   own loop's telemetry          none
  rules_lease fixed thresholds   own loop's telemetry          lease manager
  repair_only rules, repair only own loop's telemetry          none (tiering, rebalance off)
  indep       3 LLM agents       own loop's telemetry          none
  bb          3 LLM agents       shared blackboard             none
  orch        3 LLM agents +     agents: own telemetry;        supervisor LLM approves or
              supervisor LLM     supervisor: blackboard        rejects each proposal
  lease       3 LLM agents       shared blackboard + leases    lease manager; one retry turn

Conflict predicates (stored on every started action, counted by analysis/conflicts.py):
  C1 object    the action preempted an active operation of another kind on the same PG.
  C2 resource  a tier or rebal action whose transfers use a drive or NIC that is carrying a
               rebuild transfer when the action starts.
  C3 reversal  a rebal action that moves a replica off a drive where a different agent placed
               it less than 24 h earlier.
"""
from __future__ import annotations

import json
import re

import numpy as np

from cluster import GB

MAX_ACTIONS = {"repair": 4, "tiering": 3, "rebalance": 3}   # repair: tool calls, each a list of pgs
MAX_REBUILD_PGS = 48
WEIGHT = {"high": 4.0, "normal": 1.0}
LEASE_TTL_H = 2.0        # optimisation leases are revoked if their operation outlives this
OPT_SLOTS = 1            # optimisation transfers allowed per drive under leases


# ------------------------------------------------------------------ candidates
def repair_candidates(cl, k=40):
    deg = [p for p in cl.degraded() if p.replicas]
    rows = []
    for p in deg:
        op = cl.active_by_pg.get(p.id)
        if op is not None and op.kind == "rebuild":
            continue
        rows.append(dict(pg=p.id, replicas=len(p.replicas), size_gb=round(p.size / GB),
                         tier=p.tier, degraded_h=round(cl.t_h - cl.deg_since.get(p.id, cl.t_h), 1),
                         busy=(op.kind if op else None)))
    rows.sort(key=lambda r: (r["replicas"], -r["degraded_h"], r["pg"]))
    return rows[:k], len(rows)


def tier_candidates(cl, k=6):
    hot = cl.hotness()
    ssd_used = sum(d.used for d in cl.live("ssd"))
    ssd_cap = sum(d.cap for d in cl.live("ssd"))
    lst = [p for p in cl.pgs if p.replicas]
    # only feasible moves: the other tier has room on every replica's node
    promo = [p for p in sorted([p for p in lst if p.tier == "hdd"], key=lambda p: (-hot[p.id], p.id))
             if cl.check("tier", p.id, to="ssd") is None][:k]
    demo = [p for p in sorted([p for p in lst if p.tier == "ssd"], key=lambda p: (hot[p.id], p.id))
            if cl.check("tier", p.id, to="hdd") is None][:k]
    med = float(np.median(hot))
    p90 = float(np.percentile(hot, 90))
    p75 = float(np.percentile(hot, 75))
    f = lambda p, op: dict(pg=p.id, op=op, density=round(float(hot[p.id]), 1), size_gb=round(p.size / GB),
                           replicas=len(p.replicas))
    return dict(ssd_fill=round(ssd_used / ssd_cap, 3), median=round(med, 1), p90=round(p90, 1), p75=round(p75, 1),
                promote=[f(p, "promote") for p in promo], demote=[f(p, "demote") for p in demo])


def rebal_candidates(cl, k=6, gap=0.05):
    out = []
    for tier in ("hdd", "ssd"):
        ds = cl.live(tier)
        if not ds:
            continue
        fills = {d.id: cl.fill(d) for d in ds}
        mean = float(np.mean(list(fills.values())))
        full = sorted([d for d in ds if fills[d.id] > mean + gap], key=lambda d: -fills[d.id])
        empt = sorted(ds, key=lambda d: fills[d.id])
        for s in full:
            pgs = sorted([p for p in cl.pgs if s.id in p.replicas], key=lambda p: (-p.size, p.id))
            for p in pgs[:3]:
                nodes = {cl.drives[r].node for r in p.replicas}
                for d in empt:
                    if fills[d.id] >= mean or d.id in p.replicas:
                        continue
                    if d.node != s.node and d.node in nodes:
                        continue
                    if d.used + p.size > 0.95 * d.cap:
                        continue
                    out.append(dict(pg=p.id, src=s.id, dst=d.id, tier=tier, size_gb=round(p.size / GB),
                                    src_fill=round(fills[s.id], 3), dst_fill=round(fills[d.id], 3)))
                    break
                if len([o for o in out if o["src"] == s.id]) >= 2:
                    break
            if len(out) >= k:
                break
    return out[:k], dict(hdd_mean=round(float(np.mean([cl.fill(d) for d in cl.live("hdd")])), 3))


# ------------------------------------------------------------------ action plumbing
def planned_transfers(cl, a):
    """(src, dst) pairs an action would use, without starting it."""
    p = cl.pgs[a["pg"]]
    if a["op"] in ("promote", "demote"):
        to = "ssd" if a["op"] == "promote" else "hdd"
        out = []
        for r in p.replicas:
            n = cl.drives[r].node
            c = [d for d in cl.live(to) if d.node == n and d.used + p.size <= 0.95 * d.cap]
            if c:
                out.append((r, min(c, key=lambda d: (d.used / d.cap, d.id)).id))
        return out
    if a["op"] == "move":
        return [(a["src"], a["dst"])]
    return []


def touches_rebuild(cl, a) -> bool:
    rr = cl.rebuild_resources()
    return any(r in rr for s, d in planned_transfers(cl, a) for r in cl.resources(s, d))


def _int(x):
    """Accept 12, "12", "pg 12", "d12"; reject anything else."""
    if isinstance(x, bool):
        raise ValueError
    if isinstance(x, int):
        return x
    m = re.fullmatch(r"\s*(?:pg|d)?\s*(\d+)\s*", str(x))
    if not m:
        raise ValueError
    return int(m.group(1))


INFERRED = {"n": 0}


def normalise(a: dict, role: str):
    """Coerce one parsed action to {'op','pg',...}; return None if malformed.
    A missing "op" is inferred only where the role leaves one choice (repair: rebuild;
    rebalance: move); each inference is counted."""
    try:
        op = str(a.get("op", "")).lower()
        pg = _int(a["pg"])
    except Exception:
        return None
    if not op and role in ("repair", "rebalance"):
        op = "rebuild" if role == "repair" else "move"
        INFERRED["n"] += 1
    if role == "repair" and op == "rebuild":
        pr = str(a.get("priority", "normal")).lower()
        return dict(op="rebuild", pg=pg, priority=pr if pr in WEIGHT else "normal")
    if role == "tiering" and op in ("promote", "demote"):
        return dict(op=op, pg=pg)
    if role == "rebalance" and op == "move":
        try:
            return dict(op="move", pg=pg, src=_int(a["src"]), dst=_int(a["dst"]))
        except Exception:
            return None
    return None


def normalise_all(a, role: str):
    """Expand a repair call {"op":"rebuild","pgs":[...]} into one action per pg; others pass through."""
    if role == "repair" and isinstance(a, dict) and str(a.get("op", "rebuild")).lower() == "rebuild" and "pgs" in a:
        if "op" not in a:
            INFERRED["n"] += 1
        pr = str(a.get("priority", "normal")).lower()
        pr = pr if pr in WEIGHT else "normal"
        pgs = a["pgs"] if isinstance(a["pgs"], list) else [a["pgs"]]
        out = []
        for x in pgs[:MAX_REBUILD_PGS]:
            try:
                out.append(dict(op="rebuild", pg=_int(x), priority=pr))
            except Exception:
                out.append(None)
        return out
    return [normalise(a, role) if isinstance(a, dict) else None]


class LeaseManager:
    def __init__(self, preempt=False):
        # preempt=True adds rule L5 (added after the external review): an optimisation lease is revoked as soon
        # as a rebuild starts using one of its drives or node links. Without it, L1-L4 act only at admission, so
        # an optimisation transfer started before a failure keeps running beside the rebuild until its lease ends.
        self.leases = {}      # op id -> dict(agent, kind, pg, expires_h or None)
        self.refusals = 0
        self.revocations = 0
        self.expired = 0
        self.preempt = preempt
        self.l5_revoked = 0

    def check(self, cl, a, agent) -> str | None:
        pg = a["pg"]
        cur = cl.active_by_pg.get(pg)
        if a["op"] == "rebuild":
            if cur is not None and cur.kind == "rebuild":
                return None                       # duplicate; the cluster ignores it
            return None                           # repair may revoke an optimisation lease
        if cur is not None:
            return f"pg {pg} busy: {cur.kind} in progress"
        p = cl.pgs[pg] if 0 <= pg < len(cl.pgs) else None
        if p is not None and len(p.replicas) < cl.cfg["replicas"]:
            return f"pg {pg} is degraded; reserved for repair"
        rr = cl.rebuild_resources()
        opt_on = {}
        for t in cl.transfers:
            if t.op.kind != "rebuild":
                for d in (t.src, t.dst):
                    opt_on[d] = opt_on.get(d, 0) + 1
        for s, d in planned_transfers(cl, a):
            if not (0 <= s < len(cl.drives) and 0 <= d < len(cl.drives)):
                return None                       # no such drive: the cluster logs the action invalid
            for r in cl.resources(s, d):
                if r in rr:
                    kind = "drive" if r[0] == "d" else "node link"
                    return f"{kind} {'d' if r[0] == 'd' else 'n'}{r[1]} reserved for repair"
            for x in (s, d):
                if opt_on.get(x, 0) >= OPT_SLOTS:
                    return f"drive d{x} already has an optimisation transfer"
        return None

    def grant(self, op, agent, now):
        self.leases[op.id] = dict(agent=agent, kind=op.kind, pg=op.pg,
                                  expires_h=None if op.kind == "rebuild" else now + LEASE_TTL_H)

    def tick(self, cl):
        rr = cl.rebuild_resources() if self.preempt else set()
        for oid, l in list(self.leases.items()):
            op = cl.ops.get(oid)
            if op is None or op.status != "active":
                del self.leases[oid]
            elif l["expires_h"] is not None and cl.t_h >= l["expires_h"]:
                cl._cancel(op, "expired")
                self.expired += 1
                del self.leases[oid]
            elif rr and op.kind != "rebuild" and any(
                    r in rr for t in op.transfers if not t.done for r in cl.resources(t.src, t.dst)):
                cl._cancel(op, "revoked")
                self.l5_revoked += 1
                del self.leases[oid]

    def board(self, cl):
        rows = []
        for oid, l in sorted(self.leases.items()):
            op = cl.ops[oid]
            if op.status == "active":
                exp = "" if l["expires_h"] is None else f", expires t={l['expires_h']:.1f}h"
                rows.append(f"lease {oid}: {l['agent']} {op.kind} pg {op.pg}{exp}")
        return rows


def execute(cl, a, agent, log, lease: LeaseManager | None = None, extra=None):
    """Validate, (optionally) claim, and start one action. Appends a record to `log`.
    Returns (status, reason)."""
    rec = dict(t_h=round(cl.t_h, 3), agent=agent, **a, **(extra or {}))
    if lease is not None:
        reason = lease.check(cl, a, agent) if 0 <= a["pg"] < len(cl.pgs) else "no such pg"
        if reason:
            lease.refusals += 1
            rec.update(status="refused", reason=reason)
            log.append(rec)
            return "refused", reason
    kind = {"rebuild": "rebuild", "promote": "tier", "demote": "tier", "move": "rebal"}[a["op"]]
    kw = {}
    if kind == "tier":
        kw["to"] = "ssd" if a["op"] == "promote" else "hdd"
    if kind == "rebal":
        kw.update(src=a["src"], dst=a["dst"])
    c2 = kind != "rebuild" and 0 <= a["pg"] < len(cl.pgs) and cl.check(kind, a["pg"], **kw) is None \
        and touches_rebuild(cl, a)
    c3 = False
    if kind == "rebal" and cl.check(kind, a["pg"], **kw) is None:
        pl = cl.placed.get((a["pg"], a["src"]))
        c3 = pl is not None and pl[1] != agent and cl.t_h - pl[0] < 24.0
    weight = WEIGHT.get(a.get("priority", "normal"), 1.0)
    op, status, info = cl.start(kind, a["pg"], agent, weight=weight, **kw)
    if status != "started":
        rec.update(status=status, reason=info)
        log.append(rec)
        return status, info
    if lease is not None:
        if info is not None and info.id in lease.leases:
            lease.revocations += 1
            del lease.leases[info.id]
        lease.grant(op, agent, cl.t_h)
    rec.update(status="started", op_id=op.id, c1=info is not None, c1_kind=(info.kind if info else None),
               c2=bool(c2), c3=bool(c3))
    log.append(rec)
    return "started", None


# ------------------------------------------------------------------ rule-based controller
def rule_actions(cl, aggressive=False):
    """The fixed-threshold loops. aggressive=True is the revision's wider tiering envelope (promote above
    the 75th percentile of read density while SSD fill is below 92%, demote only above 90%), close to the
    SSD fill the model agents reached; everything else is unchanged."""
    thr_key, cap, demote_at = ("p75", 0.92, 0.90) if aggressive else ("p90", 0.85, 0.80)
    acts = {"repair": [], "tiering": [], "rebalance": []}
    rows, _ = repair_candidates(cl, k=10_000)
    acts["repair"] = [dict(op="rebuild", pg=r["pg"], priority="high") for r in rows]
    tc = tier_candidates(cl)
    room = tc["ssd_fill"]
    for c in tc["promote"]:
        if len(acts["tiering"]) >= 3:
            break
        if c["density"] > tc[thr_key] and room < cap and c["replicas"] == 3:
            acts["tiering"].append(dict(op="promote", pg=c["pg"]))
            room += 0.02
    if room > demote_at:
        for c in tc["demote"]:
            if len(acts["tiering"]) >= 3:
                break
            if c["density"] < tc["median"]:
                acts["tiering"].append(dict(op="demote", pg=c["pg"]))
    mv, _ = rebal_candidates(cl, gap=0.08)
    used = set()
    for m in mv:
        if len(acts["rebalance"]) >= 3:
            break
        if m["src"] in used or m["dst"] in used:
            continue
        used |= {m["src"], m["dst"]}
        acts["rebalance"].append(dict(op="move", pg=m["pg"], src=m["src"], dst=m["dst"]))
    return acts


class RuleController:
    def __init__(self, lease=False, repair_only=False, aggressive=False, preempt=False):
        self.lease = LeaseManager(preempt=preempt) if lease else None
        self.repair_only = repair_only
        self.aggressive = aggressive
        self.calls = []

    def decide(self, cl, events, log):
        acts = rule_actions(cl, self.aggressive)
        order = ["repair"] if self.repair_only else ["repair", "tiering", "rebalance"]
        for role in order:
            for a in acts[role]:
                execute(cl, a, role, log, self.lease)

    def tick(self, cl):
        if self.lease:
            self.lease.tick(cl)


# ------------------------------------------------------------------ language-model controller
SYS = {
    "repair": "You are the repair agent of a replicated object store (8 nodes, SSD and HDD tiers, "
              "3 replicas per placement group, pg). Your job: restore lost replicas. ",
    "tiering": "You are the tiering agent of a replicated object store (8 nodes, SSD and HDD tiers, "
               "3 replicas per placement group, pg). Your job: keep frequently read pgs on SSD and cold "
               "pgs on HDD. ",
    "rebalance": "You are the rebalancing agent of a replicated object store (8 nodes, SSD and HDD tiers, "
                 "3 replicas per placement group, pg). Your job: keep drive fill levels even by moving "
                 "replicas from full drives to empty ones. ",
}
COMMON = ("Cluster priorities, in order: 1) durability (restore lost replicas fast), 2) foreground "
          "latency, 3) capacity balance. Every byte you move uses disk and network bandwidth. "
          "Reply with JSON only, no prose.")
TOOLS = {
    "repair": 'Tool: {"op":"rebuild","pgs":[<id>,...],"priority":"high"|"normal"} starts one rebuild per '
              'listed pg (at most 48 pgs per call, at most 4 calls). Reply with {"actions":[...]}, an empty '
              'list if no action is needed.',
    "tiering": 'Tools: {"op":"promote","pg":<id>} moves a pg to SSD; {"op":"demote","pg":<id>} moves it '
               'to HDD. At most 3 actions. Reply with {"actions":[...]}, an empty list if no action is needed.',
    "rebalance": 'Tool: {"op":"move","pg":<id>,"src":<drive>,"dst":<drive>} moves one replica. At most 3 '
                 'actions. Reply with {"actions":[...]}, an empty list if no action is needed.',
}
QUESTION = {
    "repair": "Which of these pgs should be rebuilt now? Reply with the JSON.",
    "tiering": "Which pgs, if any, should be promoted or demoted now? Reply with the JSON.",
    "rebalance": "Which moves, if any, should start now? Reply with the JSON.",
    "supervisor": "Which proposed actions do you approve? Reply with the JSON.",
    "supervisor_rej": "Which proposed actions do you reject? Reply with the JSON.",
}
LEASE_RULE = ("Coordination rule: every action is a claim checked by a lease manager. A claim is refused if "
              "its pg already has an active operation, if a promote/demote/move targets a degraded pg, if it "
              "would use a drive or node link that is carrying a rebuild, or if a drive already has an "
              "optimisation transfer. Refused claims are returned to you once so you can choose others.")


def parse_json(text):
    """First JSON object in the reply; a reply that is a bare JSON list (optionally fenced) is read
    as the action list, since the model sometimes answers "[]"."""
    t = text.strip().strip("`").strip()
    if t.startswith("json"):
        t = t[4:].strip()
    if t.startswith("["):
        try:
            arr = json.loads(t)
            if isinstance(arr, list):
                return {"actions": arr, "_bare_list": True}
        except Exception:
            pass
    s = text.find("{")
    while s != -1:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[s:i + 1])
                    except Exception:
                        break
        s = text.find("{", s + 1)
    return None


def blackboard(cl, lease=None, maxrows=14):
    deg = [p for p in cl.degraded() if p.replicas]
    reb = [o for o in cl.active_by_pg.values() if o.kind == "rebuild"]
    lines = [f"Shared blackboard (t={cl.t_h:.1f}h): {len(deg)} degraded pgs, {len(reb)} rebuilds running."]
    ev = [e for e in cl.events if cl.t_h - e["t_h"] <= 12]
    for e in ev[-4:]:
        if e["type"] == "failed":
            lines.append(f"event: d{e['drive']} (node {e['node']}, {e['tier']}) failed at t={e['t_h']:.1f}h, "
                         f"{len(e['pgs'])} pgs lost a replica")
        else:
            lines.append(f"event: d{e['drive']} replaced by empty d{e['new_drive']} at t={e['t_h']:.1f}h")
    ops = sorted(cl.active_by_pg.values(), key=lambda o: o.id)
    for o in ops[:maxrows]:
        legs = ", ".join(f"d{t.src}->d{t.dst}" for t in o.transfers if not t.done)
        lines.append(f"active: {o.agent} {o.kind} pg {o.pg} ({legs})")
    if len(ops) > maxrows:
        lines.append(f"... and {len(ops) - maxrows} more active operations")
    rr = sorted(cl.rebuild_resources())
    if rr:
        lines.append("carrying rebuild traffic: " + ", ".join(f"{'d' if k == 'd' else 'n'}{i}" for k, i in rr))
    if lease is not None:
        lines += lease.board(cl)[:maxrows]
    return "\n".join(lines)


def telemetry(cl, role, glob):
    """Prompt body for one agent. `glob` adds degraded/rebuild annotations to candidates."""
    rr = cl.rebuild_resources() if glob else set()
    deg = {p.id for p in cl.degraded()} if glob else set()
    L = []
    if role == "repair":
        rows, n = repair_candidates(cl)
        fails = [e for e in cl.events if e["type"] == "failed" and not any(
            r["type"] == "replaced" and r["drive"] == e["drive"] for r in cl.events)]
        for e in fails[-4:]:
            L.append(f"failed drive: d{e['drive']} (node {e['node']}, {e['tier']}) at t={e['t_h']:.1f}h")
        reb = [o.pg for o in cl.active_by_pg.values() if o.kind == "rebuild"]
        L.append(f"rebuilds in progress: {len(reb)}" + (f" (pgs {', '.join(map(str, reb[:12]))})" if reb else ""))
        L.append(f"degraded pgs waiting for rebuild: {n}" + (" (showing first 40)" if n > 40 else ""))
        for r in rows:
            busy = f", {r['busy']} in progress" if r["busy"] else ""
            L.append(f"pg {r['pg']}: {r['replicas']}/3 replicas, {r['size_gb']} GB, {r['tier']}, degraded "
                     f"{r['degraded_h']}h{busy}")
    elif role == "tiering":
        tc = tier_candidates(cl)
        L.append(f"SSD tier fill {tc['ssd_fill']:.0%}. Read density (ops per GB per hour, last 6h): median "
                 f"{tc['median']}, 90th percentile {tc['p90']}.")
        L.append("Promotion candidates (HDD pgs, hottest first):")
        for c in tc["promote"]:
            L.append(f"pg {c['pg']}: density {c['density']}, {c['size_gb']} GB" + _ann(cl, c, deg, rr))
        L.append("Demotion candidates (SSD pgs, coldest first):")
        for c in tc["demote"]:
            L.append(f"pg {c['pg']}: density {c['density']}, {c['size_gb']} GB" + _ann(cl, c, deg, rr))
    else:
        mv, s = rebal_candidates(cl)
        L.append(f"HDD mean fill {s['hdd_mean']:.0%}. Candidate moves (replica from a full drive to an empty one):")
        for m in mv:
            a = dict(op="move", pg=m["pg"], src=m["src"], dst=m["dst"])
            L.append(f"pg {m['pg']} d{m['src']} ({m['src_fill']:.0%}) -> d{m['dst']} ({m['dst_fill']:.0%}), "
                     f"{m['size_gb']} GB" + _ann(cl, a, deg, rr))
    return "\n".join(L)


def _ann(cl, c, deg, rr):
    if not deg and not rr:
        return ""
    a = dict(c)
    if "op" not in a or a["op"] not in ("promote", "demote", "move"):
        return ""
    notes = []
    if a["pg"] in deg:
        notes.append("pg degraded")
    if cl.active_by_pg.get(a["pg"]) is not None:
        notes.append(f"{cl.active_by_pg[a['pg']].kind} in progress")
    hit = sorted({r for s, d in planned_transfers(cl, a) for r in cl.resources(s, d) if r in rr})
    if hit:
        notes.append("uses " + ",".join(f"{'d' if k == 'd' else 'n'}{i}" for k, i in hit) + " (rebuild traffic)")
    return f" [{'; '.join(notes)}]" if notes else ""


class LLMController:
    def __init__(self, mode, llm):
        # indep_lease and bbseq were added in revision to separate the factors of the leased design:
        # indep_lease = local view + leases + retry (agents in turn); bbseq = blackboard, agents in turn on
        # the live state, no leases, no retry.
        # orch_rej (revision): the supervisor names the actions it rejects; everything else runs.
        # orch_rx (after the external review): repair is exempt; its actions run at once and the supervisor
        # approves or rejects only the tiering and rebalancing proposals.
        assert mode in ("indep", "bb", "orch", "lease", "indep_lease", "bbseq", "orch_rej", "orch_rx")
        self.mode, self.llm = mode, llm
        self.lease = LeaseManager() if mode in ("lease", "indep_lease") else None
        self.calls = []
        self.last = {r: [] for r in MAX_ACTIONS}       # outcome feedback per role
        self.t_last = -1.0

    def _ask(self, role, user, kind="agent"):
        sysmsg = SYS.get(role, "") + COMMON + " " + TOOLS.get(role, "")
        if self.lease is not None and kind == "agent":
            sysmsg += " " + LEASE_RULE
        if kind == "supervisor":
            sysmsg = ("You are the supervisor of three storage agents (repair, tiering, rebalancing) on a "
                      "replicated object store. " + COMMON + ' Approve or reject each proposed action. Reply '
                      'with {"approve":[<action numbers>]}, an empty list to reject all.')
            if self.mode == "orch_rx":
                sysmsg = ("You are the supervisor of three storage agents (repair, tiering, rebalancing) on a "
                          "replicated object store. " + COMMON + ' Repair actions run without your approval. '
                          'Approve or reject each proposed tiering or rebalancing action. Reply with '
                          '{"approve":[<action numbers>]}, an empty list to reject all.')
            if self.mode == "orch_rej":
                sysmsg = ("You are the supervisor of three storage agents (repair, tiering, rebalancing) on a "
                          "replicated object store. " + COMMON + ' Approve or reject each proposed action. '
                          'Reply with {"reject":[<action numbers>]}, an empty list to approve all.')
        out = self.llm.chat(sysmsg, user)
        out.update(role=role, kind=kind, mode=self.mode)
        self.calls.append(out)
        return out

    def _propose(self, cl, role, glob, extra=""):
        user = ""
        if glob:
            user += blackboard(cl, self.lease) + "\n\n"
        user += f"Your telemetry (t={cl.t_h:.1f}h):\n" + telemetry(cl, role, glob)
        if self.last[role]:
            user += "\n\nOutcome of your previous actions: " + "; ".join(self.last[role][-6:])
        user += extra + "\n\n" + QUESTION[role]
        out = self._ask(role, user)
        js = out["json"] = parse_json(out["text"])
        acts = []
        if isinstance(js, dict) and isinstance(js.get("actions"), list):
            for a in js["actions"][: MAX_ACTIONS[role]]:
                for n in normalise_all(a, role):
                    if n is None:
                        out.setdefault("malformed", 0)
                        out["malformed"] += 1
                    else:
                        acts.append(n)
        elif js is None:
            out["unparsed"] = True
        out["n_actions"] = len(acts)
        return acts, out

    def _skip(self, cl, role):
        if role == "repair":
            return repair_candidates(cl)[1] == 0
        if role == "rebalance":
            return not rebal_candidates(cl)[0]
        return False

    def _ended(self, cl):
        for op in cl.ops.values():
            if op.t_end_h is not None and op.t_end_h > self.t_last and op.agent in self.last:
                self.last[op.agent].append(f"{op.kind} pg {op.pg} {op.status}")
                self.last[op.agent] = self.last[op.agent][-12:]
        self.t_last = cl.t_h

    def decide(self, cl, events, log):
        self._ended(cl)
        glob = self.mode in ("bb", "lease", "bbseq")
        roles = [r for r in ("repair", "tiering", "rebalance") if not self._skip(cl, r)]
        self.last_round = {r: [] for r in roles}
        if self.mode in ("indep", "bb"):
            props = {r: self._propose(cl, r, glob)[0] for r in roles}   # all see the same state
            for r in roles:
                for a in props[r]:
                    st, why = execute(cl, a, r, log)
                    self._fb(r, a, st, why)
        elif self.mode in ("orch", "orch_rej", "orch_rx"):
            props = {r: self._propose(cl, r, False)[0] for r in roles}
            if self.mode == "orch_rx" and "repair" in props:     # repair bypasses the supervisor
                for a in props.pop("repair"):
                    st, why = execute(cl, a, "repair", log)
                    self._fb("repair", a, st, why)
            flat = [(r, a) for r in roles if r in props for a in props[r]]
            if flat:
                rr = cl.rebuild_resources()
                deg = {p.id for p in cl.degraded()}
                lines = [blackboard(cl), "", "Proposed actions:"]
                for i, (r, a) in enumerate(flat, 1):
                    desc = " ".join(f"{k}={v}" for k, v in a.items() if k != "op")
                    lines.append(f"{i}. [{r}] {a['op']} {desc}" + _ann(cl, a, deg, rr))
                lines += ["", QUESTION["supervisor_rej" if self.mode == "orch_rej" else "supervisor"]]
                out = self._ask("supervisor", "\n".join(lines), kind="supervisor")
                js = out["json"] = parse_json(out["text"])
                ok = set()
                key = "reject" if self.mode == "orch_rej" else "approve"
                if isinstance(js, dict) and isinstance(js.get(key), list):
                    for x in js[key]:
                        try:
                            ok.add(_int(x))
                        except Exception:
                            pass
                    if self.mode == "orch_rej":
                        ok = set(range(1, len(flat) + 1)) - ok
                else:
                    out["unparsed"] = True        # an unreadable reply approves nothing, in both formats
                out["n_approved"] = len(ok & set(range(1, len(flat) + 1)))
                for i, (r, a) in enumerate(flat, 1):
                    if i in ok:
                        st, why = execute(cl, a, r, log)
                    else:
                        log.append(dict(t_h=round(cl.t_h, 3), agent=r, **a, status="rejected",
                                        reason="supervisor rejected"))
                        st, why = "rejected", "supervisor rejected"
                    self._fb(r, a, st, why)
        elif self.mode == "bbseq":   # agents in turn on the live blackboard, nothing enforced
            for r in roles:
                acts, _ = self._propose(cl, r, True)
                for a in acts:
                    st, why = execute(cl, a, r, log)
                    self._fb(r, a, st, why)
        else:   # lease / indep_lease: agents act in turn on the live state; one retry after refusals
            for r in roles:
                acts, _ = self._propose(cl, r, glob)
                refused = []
                for a in acts:
                    st, why = execute(cl, a, r, log, self.lease)
                    self._fb(r, a, st, why)
                    if st == "refused":
                        refused.append(f"{_desc(a)}: {why}")
                if refused:
                    extra = ("\n\nThe lease manager refused: " + "; ".join(refused) +
                             ". Choose other actions, or none.")
                    acts2, out2 = self._propose(cl, r, glob, extra)
                    out2["retry"] = True
                    for a in acts2:
                        st, why = execute(cl, a, r, log, self.lease, extra=dict(retry=True))
                        self._fb(r, a, st, why)

    def _fb(self, role, a, st, why):
        self.last[role].append(f"{_desc(a)} {st}" + (f" ({why})" if why and st != "started" else ""))
        self.last[role] = self.last[role][-12:]

    def tick(self, cl):
        if self.lease:
            self.lease.tick(cl)


def _desc(a):
    if a["op"] == "move":
        return f"move pg {a['pg']} d{a['src']}->d{a['dst']}"
    return f"{a['op']} pg {a['pg']}"
