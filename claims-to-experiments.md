# Claims to experiments

Every number in the paper's Results, Discussion, Conclusion and abstracts comes from one of the
files below. Run the commands from `companion/analysis/` after the grid (`run_all.sh`) has written
`results/`.

| Paper element | Source file | Field or command |
|---|---|---|
| Table `tab:main` | `results/summary.json` | `<model>.per_arch.<arch>.{at_risk_pg_h, critical_pg_h, rebuild_wait_h, p99_ms, conflicts_per_day, tb_moved, tokens_per_day}`; rule references under `none`; LaTeX rows printed by `python make_tex.py` |
| Table `tab:exposure` | `results/summary.json` | `per_arch.<arch>.{lost_replicas, risk_per_loss_h, opt_started, conflict_share, hdd_fill_std_mean}` (defined in `make_tables.py:exposure`) |
| Table `tab:paired` | `results/summary.json` | `qwen2.5-7b-q4.paired.<arch>-vs-{rules_lease, rules_aggr_lease}.<metric>.{mean_diff, lo, hi, higher_in, lower_in, p_t}` |
| Holm-adjusted p-values (Results, Threats) | `results/summary.json` | `qwen2.5-7b-q4.paired.<arch>-vs-{rules_lease, rules_aggr_lease}.at_risk_pg_h.p_holm`, family = indep, bb, orch, lease |
| Table `tab:audit`, supervisor denominators | `results/call_audit.json` | `python call_audit.py`; `sup_calls`, `sup_calls_with_repair`, `sup_repair_proposed`, `sup_repair_rejected`, `sup_all_reject_any`, `sup_all_repair_rejected`, `sup_rejected_in_all_reject` |
| Rebuilds cancelled; same-epoch collisions (152 of 375, 35 of 51, ...) | per-run `actions.jsonl`, `ops.jsonl` | `python log_checks.py`, section 1 |
| Retry turns (875, 8 malformed; 218 tiering, 0 malformed) | per-run `calls.jsonl` | `python log_checks.py`, section 2 |
| 3B repair agent: when it acted and list length | per-run `calls.jsonl` | `python log_checks.py`, section 3 |
| Table `tab:ablation` | `results/summary.json` | `paired.<a>-vs-<b>` for the pairs listed in `make_tex.py:factor_table` (sign reversed where only `<b>-vs-<a>` exists) |
| Table `tab:sens` | `results/summary.json` | `none_bg0.1`, `none_bg0.15`, `none`, `none_bg0.5` → `per_arch.<arch>.{at_risk_pg_h, conflicts_per_day, tb_moved, tb_wasted_total, hdd_fill_std_mean, lease_refusals, lease_expired}` and `paired.rules-vs-rules_lease` |
| Seed-7 loss common to every controller; L5 changes at-risk by ≤1.6 PG-h | `results/summary.json` | `data_loss_pgs` per run; `none*.paired["rules_lease5-vs-rules_lease"]`; `lease_l5_revoked` in each `rules_lease5` run |
| Seed-7 cause: PG 152's rebuild (d5→d61) gets no background bandwidth until 14.0 h (source drive and both node links full of foreground); 53% / 27% of the copy done under repair alone / Rules + leases at β = 0.25; at β = 0.50 repair alone finishes, Rules + leases reaches 54% while PG 317's rebuild reads from d61 | `results/replay_pg152.txt` | `python analysis/replay_pg152.py all` (rule controllers, exact replay of the committed runs) |
| Wilcoxon robustness, critical-hour medians | `results/summary.json` | `p_wilcoxon`, `median_diff` in each paired cell; `median`/`min`/`max` per metric in `per_arch` |
| Token-cap replies (132 leased, 31 of 92 unparsed) | `results/qwen2.5-7b-q4/*/seed*/calls.jsonl` | calls with `completion_tokens` = 256 |
| Smaller-model arm | `results/summary.json` | `qwen2.5-3b-q4.per_arch`; data loss from `data_loss_pgs` in each run's `summary.json` |
| Figure `fig:timeline` | per-run `events.jsonl`, `ops.jsonl` | `python make_figures.py`; prints the area under each curve beside the simulator's at-risk total |
| Figure `fig:arch` | `figures/fig_arch.tex` | standalone TikZ source of `figures/fig_arch.pdf` |
| Conflict counts by predicate and agent | per-run `actions.jsonl` | `python conflicts.py` (cross-checks C1 against preempted operations) |
| Malformed replies after refusals | per-run `calls.jsonl` | role `tiering`, first-turn calls; refusal in the "Outcome of your previous actions" text vs `malformed` |
| Per-call latency and tokens | per-run `calls.jsonl` | `seconds`, `prompt_tokens`, `completion_tokens` (laptop cells are seeds 1–5 of the four main designs) |
| Reject-list vs approve-list rejection shares per seed | `results/call_audit.json` | `sup_repair_rejected / sup_repair_proposed` per seed for `orch` and `orch_rej` |
| Latency regimes: SSD fill, served share vs oracle (Results, Latency) | `results/tiering_modes.json` | `python tiering_modes.py --json ../results/tiering_modes.json`; fields `share`, `oracle`, `gap`, `fill_max`, `p99` |
| PG 473 blocked by full node SSDs (Results, Latency) | per-run `ops.jsonl`, simulator replay | `python hot_pg_replay.py --arch rules_aggr_lease --seed 1 --pg 473` (also seeds 2, 8, 9); completed tier moves of pg 473 from `ops.jsonl` |
| Cross-machine reproducibility | `results/repro_check/` | `python repro_compare.py`; second check in `repro_check_sha256_run2.txt`; third check (`orch` seed 1, alongside the Llama and `orch_rx` cells) in `repro_check_sha256_e1.txt` |
| Repair-exempt orchestrator rows of `tab:main`, `tab:exposure`, `tab:paired` and its paragraph in Results (why two designs delayed repair) | `results/summary.json` | `qwen2.5-7b-q4.per_arch.orch_rx`; `paired["orch_rx-vs-orch"]`, `["orch_rx-vs-rules_lease"]`, `["orch_rx-vs-rules_aggr_lease"]`; rows printed by `python make_tex.py` |
| Supervisor approved 910 of 2,959 optimisation proposals (31%; approve-list supervisor 54%) | per-run `actions.jsonl` | non-rebuild actions of `orch_rx` and `orch`, seeds 1–10: approved = all statuses except `rejected` |
| Seeds 4 and 8 of `orch_rx`: SSD share 25%/23%, L99 75.5/51.5 ms | per-run `summary.json` | `ssd_ops_share`, `p99_ms` of `qwen2.5-7b-q4/orch_rx/seed{4,8}` against `none/rules_lease/seed{4,8}` |
| Second model family (Llama-3.1-8B, seeds 1–3): table and text in Results | `results/summary.json`, `results/call_audit.json`, per-run `calls.jsonl` | `llama3.1-8b-q4.per_arch.*`; `python call_audit.py` (off-list targets, supervisor rejections); `python repair_idle.py` (idle repair calls, replies cut at the cap) |
| Llama leased design: 14 of 15 cut replies held 224 complete rebuild requests; at a 1,024-token cap, 585 at-risk PG-h, above Rules + leases on all 3 seeds; under leases Llama's replies name 90% of the listed waiting PGs but the four-call limit runs 47% (41% at the 256 cap); Qwen names and runs 91% (ten seeds); Llama's other designs run 61–85% | `results/llama3.1-8b-q4_cap1024/`, per-run `calls.jsonl` | `python analysis/repair_idle.py` (`capped_with_requests`, `capped_complete_requests`, `requested_share`, `ran_share`); `python analysis/family_table.py`; `llama3.1-8b-q4_cap1024.paired["lease-vs-rules_lease"]` in `summary.json` |
| Lease-manager drive-number fix leaves earlier runs unchanged | rerun of `none/rules_lease/seed1` | `python sim/run.py --arch rules_lease --seed 1 --out <tmp>`; `actions.jsonl`, `events.jsonl` and `ops.jsonl` SHA-256 equal the committed files; recorded in `results/repro_check/repro_check_sha256_fix.txt` |

Model calls use greedy decoding, so a rerun with the same model files on the same hardware and
MLX version should reproduce the action logs; other hardware may differ in floating-point detail
and so in individual replies. Numbers in the paper are rounded from the committed result files.
