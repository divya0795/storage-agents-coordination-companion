"""Trace-driven discrete-time simulator of a replicated, two-tier object store.

The cluster has nodes, each with SSD and HDD drives. Data lives in placement groups (PGs), each
replicated `replicas` ways on distinct nodes within one tier. Three kinds of background
operation move bytes: rebuild (restore a lost replica), tier (move every replica of a PG to the
other tier on the same nodes) and rebal (move one replica to another drive in the same tier).
Foreground I/O comes from an hourly per-PG trace. Each 5-minute step:
  1. foreground bytes are charged to drives and NICs;
  2. the background budget left on every drive and NIC is shared among active transfers by
     weighted max-min fairness (progressive filling);
  3. transfers progress, ops complete, metrics accumulate.
Drive failures come from a schedule; a failed drive is replaced, empty, after a delay.

Operation rule (the source of object conflicts): a PG has at most one active operation. Starting
an operation of a different kind on a PG that has one preempts (cancels) it, and the bytes it had
moved are counted as wasted. This models a placement change invalidating in-flight recovery.
A second operation of the same kind on the same PG is ignored as a duplicate.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

GB = 1e9
MB = 1e6

DEFAULTS = dict(
    nodes=8, ssd_per_node=2, hdd_per_node=6,
    ssd_cap_gb=1920.0, hdd_cap_gb=4000.0,
    ssd_bw_mbs=1500.0, hdd_bw_mbs=200.0, nic_bw_mbs=1250.0,   # 10 GbE
    bg_frac=0.25,           # background may use this share of capacity left after foreground (recovery throttle)
    ssd_service_ms=0.1, hdd_service_ms=6.0,                   # mean service time per request
    n_pgs=512, replicas=3, pg_mean_gb=90.0,
    target_hdd_fg_util=0.30, # foreground scaled so mean HDD utilisation is this if all PGs were on HDD
    init_ssd_fill=0.60,      # initial tiering: hottest PGs on SSD up to this fill
    step_s=300, horizon_h=168, warmup_h=24,
    replace_delay_h=12.0,
    rho_cap=0.95,
)


@dataclass
class Drive:
    id: int
    node: int
    tier: str
    cap: float
    used: float = 0.0          # committed bytes, including reservations for incoming transfers
    failed: bool = False
    born_h: float = 0.0


@dataclass
class PG:
    id: int
    size: float
    tier: str
    replicas: list            # live drive ids; replicas[0] serves reads


@dataclass
class Transfer:
    op: "Op"
    src: int
    dst: int
    remaining: float
    total: float
    weight: float
    done: bool = False


@dataclass
class Op:
    id: int
    kind: str                 # rebuild | tier | rebal
    pg: int
    agent: str
    t_start_h: float
    meta: dict
    transfers: list = field(default_factory=list)
    status: str = "active"    # active | completed | preempted | aborted
    t_end_h: float | None = None
    moved: float = 0.0


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


class Cluster:
    def __init__(self, cfg: dict, pg_sizes_unique: np.ndarray, hourly: dict, window_start_h: int,
                 failures: list):
        """hourly: dict hour -> (read_bytes[n_pgs], write_bytes[n_pgs], read_ops[n_pgs], write_ops[n_pgs])
        failures: list of sim hours (relative to window start) at which an HDD fails."""
        self.cfg = c = {**DEFAULTS, **cfg}
        self.dt = c["step_s"]
        self.t_h = 0.0
        self.hourly = hourly
        self.w0 = window_start_h
        self.drives: list[Drive] = []
        for n in range(c["nodes"]):
            for _ in range(c["ssd_per_node"]):
                self.drives.append(Drive(len(self.drives), n, "ssd", c["ssd_cap_gb"] * GB))
            for _ in range(c["hdd_per_node"]):
                self.drives.append(Drive(len(self.drives), n, "hdd", c["hdd_cap_gb"] * GB))
        # PG sizes: rank of the trace's unique bytes mapped to [0.5, 1.5] x mean (deterministic)
        ranks = np.argsort(np.argsort(pg_sizes_unique, kind="stable"), kind="stable")
        u = ranks / max(1, len(ranks) - 1)
        sizes = c["pg_mean_gb"] * GB * (0.5 + u)
        self.pgs = [PG(i, float(sizes[i]), "hdd", []) for i in range(c["n_pgs"])]
        self.fg_scale = self._fg_scale()
        self._initial_placement()
        self.ops: dict[int, Op] = {}
        self.active_by_pg: dict[int, Op] = {}
        self.transfers: list[Transfer] = []
        self.next_op = 0
        self.fail_sched = sorted(failures)
        self.replace_sched: list[tuple[float, int]] = []
        self.events: list[dict] = []          # failures/replacements, for agents and logs
        # metrics
        self.m = dict(at_risk_pg_h=0.0, critical_pg_h=0.0, data_loss_pgs=0,
                      bytes_done={"rebuild": 0.0, "tier": 0.0, "rebal": 0.0},
                      bytes_wasted={"rebuild": 0.0, "tier": 0.0, "rebal": 0.0},
                      fg_ops=0.0, fg_ops_ssd=0.0, hdd_fill_std_sum=0.0, steps=0)
        self.lat_n: list[np.ndarray] = []
        self.lat_m: list[np.ndarray] = []
        self.recent_ops: list[np.ndarray] = []   # per-step fg ops per PG, for hotness
        for h in range(-6, 0):                           # seed hotness with the last warm-up hours
            x = self._load(h)
            if x is not None:
                for _ in range(int(3600 / self.dt)):
                    self.recent_ops.append((x[2] + x[3]) * self.dt / 3600)
        self.deg_since: dict[int, float] = {}            # pg -> time it fell below target
        self.placed: dict[tuple, tuple] = {}             # (pg, drive) -> (time, agent) of placement

    # ---------------------------------------------------------------- setup
    def _load(self, hour: int):
        return self.hourly.get(self.w0 + hour)

    def _fg_scale(self) -> float:
        c = self.cfg
        tot = []
        for h in range(c["horizon_h"]):
            x = self._load(h)
            if x is not None:
                rb, wb, _, _ = x
                tot.append(rb.sum() + c["replicas"] * wb.sum())
        mean_bytes_h = float(np.mean(tot)) if tot else 1.0
        n_hdd = c["nodes"] * c["hdd_per_node"]
        target = c["target_hdd_fg_util"] * c["hdd_bw_mbs"] * MB * 3600 * n_hdd
        return target / max(mean_bytes_h, 1.0)

    def _initial_placement(self):
        c = self.cfg
        # initial tier from density in the warm-up day before the window
        ops = np.zeros(c["n_pgs"])
        for h in range(-c["warmup_h"], 0):
            x = self._load(h)
            if x is not None:
                ops += x[2] + x[3]
        dens = ops / np.array([p.size / GB for p in self.pgs])
        ssd_cap = sum(d.cap for d in self.drives if d.tier == "ssd") * c["init_ssd_fill"]
        fill = 0.0
        for i in np.argsort(-dens, kind="stable"):
            need = self.pgs[i].size * c["replicas"]
            if fill + need <= ssd_cap:
                self.pgs[i].tier = "ssd"
                fill += need
        for p in self.pgs:
            nodes = sorted(range(c["nodes"]), key=lambda n: _h("node", p.id, n))[: c["replicas"]]
            for n in nodes:
                cands = [d for d in self.drives if d.node == n and d.tier == p.tier]
                d = min(cands, key=lambda d: (d.used / d.cap, _h("drv", p.id, d.id)))
                d.used += p.size
                p.replicas.append(d.id)

    # ---------------------------------------------------------------- helpers
    def live(self, tier=None):
        return [d for d in self.drives if not d.failed and (tier is None or d.tier == tier)]

    def fill(self, d: Drive) -> float:
        return d.used / d.cap

    def degraded(self):
        return [p for p in self.pgs if len(p.replicas) < self.cfg["replicas"]]

    def hotness(self, window_steps=72) -> np.ndarray:
        """foreground ops per GB per hour over the last `window_steps` steps (6 h)."""
        if not self.recent_ops:
            return np.zeros(len(self.pgs))
        x = np.sum(self.recent_ops[-window_steps:], axis=0)
        hours = len(self.recent_ops[-window_steps:]) * self.dt / 3600
        return x / hours / np.array([p.size / GB for p in self.pgs])

    def resources(self, src: int, dst: int):
        a, b = self.drives[src], self.drives[dst]
        r = [("d", src), ("d", dst)]
        if a.node != b.node:
            r += [("n", a.node), ("n", b.node)]
        return r

    def rebuild_resources(self) -> set:
        s = set()
        for t in self.transfers:
            if t.op.kind == "rebuild":
                s.update(self.resources(t.src, t.dst))
        return s

    def pick_rebuild_dst(self, p: PG, allowed=None):
        nodes_used = {self.drives[r].node for r in p.replicas}
        res = [t.dst for t in self.transfers if t.op.pg == p.id]
        nodes_used |= {self.drives[r].node for r in res}
        cands = [d for d in self.live(p.tier) if d.node not in nodes_used
                 and d.used + p.size <= 0.95 * d.cap and (allowed is None or allowed(d))]
        if not cands:
            return None
        # CRUSH-like weighted choice by free capacity, deterministic per (pg, time)
        def key(d):
            u = (_h("dst", p.id, d.id, round(self.t_h, 3)) % 10**9 + 1) / (10**9 + 1)
            return -math.log(u) / max(d.cap - d.used, 1.0)   # straw2-style draw
        return min(cands, key=key)

    # ---------------------------------------------------------------- operations
    def check(self, kind: str, pg: int, **kw) -> str | None:
        """Return an error string if the action is invalid in the current state, else None."""
        c = self.cfg
        if not isinstance(pg, int) or not 0 <= pg < len(self.pgs):
            return "no such pg"
        p = self.pgs[pg]
        if not p.replicas:
            return "pg lost"
        if kind == "rebuild":
            if len(p.replicas) >= c["replicas"]:
                return "pg not degraded"
            if self.pick_rebuild_dst(p, kw.get("allowed")) is None:
                return "no eligible destination drive"
        elif kind == "tier":
            to = kw.get("to")
            if to not in ("ssd", "hdd"):
                return "bad tier"
            if p.tier == to:
                return f"pg already on {to}"
            for r in p.replicas:
                n = self.drives[r].node
                if not [d for d in self.live(to) if d.node == n and d.used + p.size <= 0.95 * d.cap]:
                    return f"no {to} capacity on node {n}"
        elif kind == "rebal":
            s, d = kw.get("src"), kw.get("dst")
            if not (isinstance(s, int) and isinstance(d, int) and 0 <= s < len(self.drives) and 0 <= d < len(self.drives)):
                return "no such drive"
            if s not in p.replicas:
                return f"pg {pg} has no replica on d{s}"
            D = self.drives[d]
            if D.failed or D.tier != p.tier:
                return f"d{d} unusable for pg {pg}"
            if d in p.replicas:
                return f"pg {pg} already on d{d}"
            if D.node != self.drives[s].node and D.node in {self.drives[r].node for r in p.replicas}:
                return f"node {D.node} already holds pg {pg}"
            if D.used + p.size > 0.95 * D.cap:
                return f"d{d} full"
        else:
            return "unknown op"
        return None

    def start(self, kind: str, pg: int, agent: str, weight: float = 1.0, **kw):
        """Start an operation. Returns (op or None, status, info).
        status: started | invalid | duplicate. info carries the preempted op, if any."""
        err = self.check(kind, pg, **kw)
        if err:
            return None, "invalid", err
        cur = self.active_by_pg.get(pg)
        if cur is not None and cur.kind == kind:
            return None, "duplicate", f"{kind} already in progress on pg {pg}"
        preempted = None
        if cur is not None:
            self._cancel(cur, "preempted")
            preempted = cur
        p = self.pgs[pg]
        op = Op(self.next_op, kind, pg, agent, self.t_h, dict(kw))
        self.next_op += 1
        if kind == "rebuild":
            src = min(p.replicas, key=lambda r: (self._load_frac(r), r))
            dst = self.pick_rebuild_dst(p, kw.get("allowed")).id
            self._add(op, src, dst, p.size, weight)
        elif kind == "tier":
            to = kw["to"]
            for r in p.replicas:
                n = self.drives[r].node
                cands = [d for d in self.live(to) if d.node == n and d.used + p.size <= 0.95 * d.cap]
                d = min(cands, key=lambda d: (d.used / d.cap, d.id))
                self._add(op, r, d.id, p.size, weight)
        elif kind == "rebal":
            self._add(op, kw["src"], kw["dst"], p.size, weight)
        op.meta.pop("allowed", None)
        self.ops[op.id] = op
        self.active_by_pg[pg] = op
        return op, "started", preempted

    def _load_frac(self, d: int) -> float:
        return sum(1 for t in self.transfers if t.src == d or t.dst == d)

    def _add(self, op: Op, src: int, dst: int, size: float, weight: float):
        self.drives[dst].used += size
        t = Transfer(op, src, dst, size, size, weight)
        op.transfers.append(t)
        self.transfers.append(t)

    def _cancel(self, op: Op, status: str):
        for t in op.transfers:
            if not t.done:
                if not self.drives[t.dst].failed:
                    self.drives[t.dst].used -= t.total
                self.m["bytes_wasted"][op.kind] += t.total - t.remaining
                if t in self.transfers:
                    self.transfers.remove(t)
            elif op.kind == "tier":       # completed leg of an unfinished tier op: discard copy
                if not self.drives[t.dst].failed:
                    self.drives[t.dst].used -= t.total
                self.m["bytes_wasted"][op.kind] += t.total
        op.status = status
        op.t_end_h = self.t_h
        if self.active_by_pg.get(op.pg) is op:
            del self.active_by_pg[op.pg]

    def _complete(self, op: Op):
        p = self.pgs[op.pg]
        if op.kind == "rebuild":
            t = op.transfers[0]
            p.replicas.append(t.dst)
            if len(p.replicas) >= self.cfg["replicas"]:
                self.deg_since.pop(p.id, None)
        elif op.kind == "rebal":
            t = op.transfers[0]
            p.replicas[p.replicas.index(t.src)] = t.dst
            self.drives[t.src].used -= p.size
        elif op.kind == "tier":
            for t in op.transfers:
                if t.src in p.replicas:
                    p.replicas[p.replicas.index(t.src)] = t.dst
                    self.drives[t.src].used -= p.size
            p.tier = op.meta["to"]
        for t in op.transfers:
            self.placed[(p.id, t.dst)] = (self.t_h, op.agent)
        for t in op.transfers:
            self.m["bytes_done"][op.kind] += t.total
        op.status = "completed"
        op.t_end_h = self.t_h
        del self.active_by_pg[op.pg]

    # ---------------------------------------------------------------- failures
    def due_events(self) -> list[dict]:
        """Apply failures/replacements due at the current time; return them."""
        out = []
        while self.fail_sched and self.fail_sched[0] <= self.t_h:
            self.fail_sched.pop(0)
            cands = [d for d in self.live("hdd")]
            # the failing drive: deterministic pick among live HDDs (hash of time)
            d = cands[_h("fail", round(self.t_h, 4), len(self.events)) % len(cands)]
            out.append(self._fail(d))
        while self.replace_sched and self.replace_sched[0][0] <= self.t_h:
            _, old = self.replace_sched.pop(0)
            o = self.drives[old]
            nd = Drive(len(self.drives), o.node, o.tier, o.cap, born_h=self.t_h)
            self.drives.append(nd)
            ev = dict(t_h=self.t_h, type="replaced", drive=old, new_drive=nd.id, node=o.node, tier=o.tier)
            self.events.append(ev)
            out.append(ev)
        return out

    def _fail(self, d: Drive) -> dict:
        d.failed = True
        for op in list(self.active_by_pg.values()):
            if any((t.src == d.id or t.dst == d.id) and not t.done for t in op.transfers):
                self._cancel(op, "aborted")
        lost = []
        for p in self.pgs:
            if d.id in p.replicas:
                p.replicas.remove(d.id)
                lost.append(p.id)
                self.deg_since.setdefault(p.id, self.t_h)
                if not p.replicas:
                    self.m["data_loss_pgs"] += 1
        d.used = 0.0
        self.replace_sched.append((self.t_h + self.cfg["replace_delay_h"], d.id))
        self.replace_sched.sort()
        ev = dict(t_h=self.t_h, type="failed", drive=d.id, node=d.node, tier=d.tier, pgs=lost)
        self.events.append(ev)
        return ev

    # ---------------------------------------------------------------- one step
    def step(self):
        c = self.cfg
        dt = self.dt
        x = self._load(int(self.t_h))
        n_pg = len(self.pgs)
        if x is None:
            rb = wb = ro = wo = np.zeros(n_pg)
        else:
            rb, wb, ro, wo = x
        frac = dt / 3600
        nd = len(self.drives)
        fg = np.zeros(nd)
        fg_ops = np.zeros(nd)
        nic_fg = np.zeros(c["nodes"])
        ops_pg = (ro + wo) * frac
        for p in self.pgs:
            if not p.replicas:
                continue
            r_b = rb[p.id] * frac * self.fg_scale
            w_b = wb[p.id] * frac * self.fg_scale
            prim = p.replicas[0]
            fg[prim] += r_b
            fg_ops[prim] += ro[p.id] * frac
            nic_fg[self.drives[prim].node] += r_b
            for r in p.replicas:
                fg[r] += w_b
                fg_ops[r] += wo[p.id] * frac
                nic_fg[self.drives[r].node] += w_b
        self.recent_ops.append(ops_pg)
        if len(self.recent_ops) > 288:
            self.recent_ops.pop(0)
        cap = np.array([(c["ssd_bw_mbs"] if d.tier == "ssd" else c["hdd_bw_mbs"]) * MB * dt for d in self.drives])
        nic_cap = c["nic_bw_mbs"] * MB * dt
        bg_cap = {("d", i): (0.0 if self.drives[i].failed else c["bg_frac"] * max(0.0, cap[i] - fg[i])) for i in range(nd)}
        for n in range(c["nodes"]):
            bg_cap[("n", n)] = c["bg_frac"] * max(0.0, nic_cap - nic_fg[n])
        used = self._share(bg_cap)
        bg_used = np.zeros(nd)
        for (k, i), v in used.items():
            if k == "d":
                bg_used[i] = v
        # latency: per-drive M/M/1 sojourn, weighted by requests
        live = np.array([not d.failed for d in self.drives])
        rho = np.minimum((fg + bg_used) / cap, c["rho_cap"])
        svc = np.array([(c["ssd_service_ms"] if d.tier == "ssd" else c["hdd_service_ms"]) for d in self.drives])
        mean_lat = svc / (1 - rho)
        sel = live & (fg_ops > 0)
        self.lat_n.append(fg_ops[sel])
        self.lat_m.append(mean_lat[sel])
        self.m["fg_ops"] += fg_ops.sum()
        self.m["fg_ops_ssd"] += sum(fg_ops[i] for i, d in enumerate(self.drives) if d.tier == "ssd")
        # progress and completion
        for t in list(self.transfers):
            if t.remaining <= 0 and not t.done:
                t.done = True
                self.transfers.remove(t)
        for op in list(self.active_by_pg.values()):
            if op.transfers and all(t.done for t in op.transfers):
                self._complete(op)
        # durability
        deg = sum(1 for p in self.pgs if 0 < len(p.replicas) < c["replicas"])
        crit = sum(1 for p in self.pgs if len(p.replicas) == 1)
        self.m["at_risk_pg_h"] += deg * frac
        self.m["critical_pg_h"] += crit * frac
        hf = [self.fill(d) for d in self.live("hdd")]
        self.m["hdd_fill_std_sum"] += float(np.std(hf))
        self.m["steps"] += 1
        self.t_h += frac

    def _share(self, bg_cap: dict) -> dict:
        """Weighted max-min fair allocation of background capacity (progressive filling)."""
        active = [t for t in self.transfers if not t.done]
        res_of = {id(t): self.resources(t.src, t.dst) for t in active}
        rate = {id(t): 0.0 for t in active}
        capleft = dict(bg_cap)
        unfrozen = set(id(t) for t in active)
        byid = {id(t): t for t in active}
        while unfrozen:
            wsum = {}
            for tid in unfrozen:
                for r in res_of[tid]:
                    wsum[r] = wsum.get(r, 0.0) + byid[tid].weight
            # per-transfer cap: remaining bytes
            lam_res = min((capleft[r] / w for r, w in wsum.items() if w > 0), default=0.0)
            lam_rem = min(((byid[tid].remaining - rate[tid]) / byid[tid].weight for tid in unfrozen), default=0.0)
            lam = max(0.0, min(lam_res, lam_rem))
            for tid in unfrozen:
                inc = lam * byid[tid].weight
                rate[tid] += inc
                for r in res_of[tid]:
                    capleft[r] -= inc
            freeze = set()
            for tid in unfrozen:
                if byid[tid].remaining - rate[tid] <= 1e-6 or any(capleft[r] <= 1e-6 * max(1.0, bg_cap[r]) for r in res_of[tid]):
                    freeze.add(tid)
            if not freeze:
                break
            unfrozen -= freeze
        used = {}
        for tid, t in byid.items():
            t.remaining -= rate[tid]
            t.op.moved += rate[tid]
            for r in res_of[tid]:
                used[r] = used.get(r, 0.0) + rate[tid]
        return used

    # ---------------------------------------------------------------- summary
    def p99_latency_ms(self) -> float:
        n = np.concatenate(self.lat_n)
        m = np.concatenate(self.lat_m)
        N = n.sum()
        if N <= 0:
            return 0.0
        lo, hi = 0.0, float(m.max() * 20)
        for _ in range(80):     # mixture of exponentials: find x with P(T > x) = 0.01
            mid = (lo + hi) / 2
            tail = float((n * np.exp(-mid / m)).sum()) / N
            lo, hi = (mid, hi) if tail > 0.01 else (lo, mid)
        return (lo + hi) / 2

    def summary(self) -> dict:
        m = self.m
        return dict(
            at_risk_pg_h=round(m["at_risk_pg_h"], 3),
            critical_pg_h=round(m["critical_pg_h"], 3),
            data_loss_pgs=m["data_loss_pgs"],
            p99_ms=round(self.p99_latency_ms(), 3),
            ssd_ops_share=round(m["fg_ops_ssd"] / max(m["fg_ops"], 1), 4),
            hdd_fill_std_mean=round(m["hdd_fill_std_sum"] / max(m["steps"], 1), 5),
            hdd_fill_std_end=round(float(np.std([self.fill(d) for d in self.live("hdd")])), 5),
            tb_done={k: round(v / 1e12, 4) for k, v in m["bytes_done"].items()},
            tb_wasted={k: round(v / 1e12, 4) for k, v in m["bytes_wasted"].items()},
            failures=sum(1 for e in self.events if e["type"] == "failed"),
            fg_scale=self.fg_scale,
        )
