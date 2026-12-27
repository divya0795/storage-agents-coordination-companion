# Companion: Agents That Share a Storage Cluster

Simulator, agent prompts and tools, raw model calls, results and analysis scripts for the paper
*Agents That Share a Storage Cluster: Coordinating Language-Model Agents for Tiering, Repair and
Rebalancing* (Chukkapalli). Code is MIT-licensed and data CC BY 4.0 (see `LICENSE`).

**Deposit.** Permanently archived on Zenodo under the concept DOI
[10.5281/zenodo.25678776](https://doi.org/10.5281/zenodo.25678776) (always resolves to the latest
version; v1.0.1 specifically: [10.5281/zenodo.25678777](https://doi.org/10.5281/zenodo.25678777)).
Source mirror at <https://github.com/divya0795/storage-agents-coordination-companion>.

## Layout

| Path | What it is |
|---|---|
| `data_prep/download.sh` | fetches the two public raw datasets (about 1.9 GB) and checks their SHA-256 |
| `data_prep/prep_azure.py` | Azure Functions blob trace -> hourly per-PG load (`data/pg_hourly.csv.gz`, `data/pg_sizes.csv`) |
| `data_prep/prep_backblaze.py` | Backblaze Q1 2025 -> failure records (`data/bb_failures.csv`) and per-model drive-days (`data/bb_models.csv`) |
| `data/` | the derived inputs above (2.2 MB) and `raw_sha256.txt` |
| `sim/cluster.py` | the cluster simulator: placement, operations, bandwidth sharing, failures, latency, metrics |
| `sim/coord.py` | candidate lists, lease manager, conflict predicates, rule and model controllers, all prompts |
| `sim/llm.py` | MLX model wrapper (greedy, token accounting) and a test double |
| `sim/run.py` | runs one (architecture, seed, model) cell |
| `run_all.sh` | the full grid; resumable |
| `run_e1.sh` | the cells added in answer to the external review (Llama-3.1-8B on the four main designs, seeds 1–3; `orch_rx` on seeds 1–10), with a reproducibility check |
| `run_remaining.sh` | the revision cells not yet run, with a reproducibility check against a committed cell (for running them on another machine) |
| `results/<model>/<arch>/seed<k>/` | `summary.json`, `actions.jsonl`, `calls.jsonl` (every prompt and reply), `events.jsonl`, `ops.jsonl` |
| `results/summary.json` | aggregated results; every number in the paper's tables comes from here |
| `analysis/make_tables.py` | builds `results/summary.json` and prints the table rows |
| `analysis/make_tex.py` | prints the LaTeX rows of every results table from `results/summary.json` |
| `analysis/call_audit.py` | audits every model call (repair coverage, off-list targets, supervisor rejections); writes `results/call_audit.json` |
| `analysis/log_checks.py` | counts quoted in the text that come from the logs (same-epoch collisions, retry turns, 3B list lengths) |
| `analysis/make_figures.py` | draws `fig_timeline.pdf` and checks its curves against the simulator's at-risk totals |
| `analysis/repair_idle.py` | counts repair calls that left waiting PGs unrepaired, split into replies cut at the output cap (256, or N for a `_cap<N>` key), empty lists and other, counts the complete rebuild requests inside the cut replies, and gives the share of listed waiting PGs each design's replies named (`requested_share`) and the share the four-call limit ran (`ran_share`) |
| `analysis/replay_pg152.py` | replays seed 7 under a rule controller and traces PG 152's rebuild (bandwidth left by the throttle, rival rebuilds); output in `results/replay_pg152.txt` |
| `analysis/conflicts.py` | tallies C1/C2/C3 per agent and cross-checks C1 against preempted operations |
| `claims-to-experiments.md` | maps every table, figure and quoted count to its source field or script |

Model keys: `none` (rule controllers), `qwen2.5-7b-q4`, `qwen2.5-3b-q4`, `llama3.1-8b-q4`. Architectures: `repair_only`,
`rules`, `rules_lease`, `rules_aggr`, `rules_aggr_lease` (rule references; the last two are the wide
tiering envelope added in revision) and `indep`, `bb`, `orch`, `lease`, `bbseq`, `indep_lease`,
`orch_rej`, `orch_rx` (model designs; the last four are the single-factor arms added in revision; `orch_rx` starts repair
without the supervisor and asks it about tiering and rebalancing only). A `_bg<x>` suffix marks the
recovery-throttle sensitivity runs.

## Results at a glance

7B model, β = 0.25, mean over seeds 1–10; full tables in `results/summary.json`
(regenerate with `analysis/make_tables.py`, LaTeX rows with `analysis/make_tex.py`).

| Controller | At-risk PG-h | Rebuild wait (h) | Conflicts/day | TB moved | Tokens/day |
|---|---|---|---|---|---|
| `rules_lease` (Rules + leases) | 322 | 0.00 | 1.2 | 12.3 | – |
| `rules_aggr_lease` (Wide rules + leases) | 299 | 0.00 | 1.3 | 18.7 | – |
| `indep` (Independent) | 314 | 0.06 | 8.3 | 27.2 | 14k |
| `bb` (Blackboard) | 372 | 0.38 | 8.5 | 27.5 | 18k |
| `orch` (Orchestrator) | 761 | 3.08 | 2.3 | 22.6 | 24k |
| `lease` (Blackboard + leases) | 311 | 0.20 | 0.9 | 20.7 | 35k |
| `bbseq` (Blackboard, in turn) | 374 | 0.21 | 8.4 | 27.6 | 20k |
| `indep_lease` (Local + leases) | 311 | 0.08 | 1.0 | 22.0 | 28k |
| `orch_rej` (Orchestrator, reject-list) | 891 | 3.54 | 0.7 | 15.2 | 23k |
| `orch_rx` (Orchestrator, repair exempt) | 327 | 0.03 | 0.7 | 10.3 | 20k |

Every 7B and rule run lost one PG, the same one (PG 152 on seed 7): three failures within 4.2 h hit its three drives while the trace's foreground peak left its rebuild no background bandwidth (see the paper's Results opening). The 3B runs (`results/qwen2.5-3b-q4/`, seeds 1–3) also lost data on seed 1, where no 7B or rule run did.

Second model family (`results/llama3.1-8b-q4/`), Llama-3.1-8B, mean over seeds 1–3; regenerate with
`analysis/family_table.py` (Qwen and rule rows on the same seeds) and `analysis/repair_idle.py`
(repair calls that started no rebuild while PGs waited). No run lost data.

| Controller | At-risk PG-h (seeds 1, 2, 3) | Rebuild wait (h) | Conflicts/day | Idle repair calls | Tokens/day |
|---|---|---|---|---|---|
| `indep` | 374 (405, 406, 312) | 0.31 | 10.5 | 4/50 | 14k |
| `bb` | 536 (353, 439, 817) | 1.16 | 10.1 | 17/65 | 18k |
| `orch` | 408 (431, 392, 399) | 0.52 | 7.6 | 6/50 | 20k |
| `lease` | 676 (613, 855, 560) | 2.55 | 1.8 | 23/66 | 39k |
| `lease`, 1,024-token cap (`llama3.1-8b-q4_cap1024/`) | 585 (742, 518, 496) | 2.04 | 2.3 | 7/57 | 38k |

`rules_lease5` and `rules_aggr_lease5` (in `results/none*/`) are the leased rule loops with rule L5, which revokes an optimisation lease as soon as a rebuild uses one of its drives or links (`LeaseManager(preempt=True)` in `sim/coord.py`). Added after the external review; they change mean at-risk hours by at most 1.6 PG-hours at any throttle setting.

## Data sources

- **Azure Functions Blob Access Trace 2020** (Romero et al., SoCC 2021), CC BY 4.0,
  https://github.com/Azure/AzurePublicDataset (file `azurefunctions-accesses-2020.csv.bz2`).
- **Backblaze Drive Stats, Q1 2025**, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data.
  Backblaze asks that users cite it as the source and not sell the data. Only per-failure records
  and per-model drive-day counts derived from it are included here.

## Environment

Python 3.9.6 on macOS, Apple M3 Pro, 18 GB, for the rule references, the 3B arm, seeds 1–5 of the
four main 7B designs and seeds 1–2 of `bbseq` and `indep_lease`. Every other 7B cell ran on an Apple
M5 Max (36 GB, Python 3.9.25, the same pinned packages and model files), five cells at a time, with
`run_parallel.sh` (seeds 3–5 of `bbseq` and `indep_lease`, `orch_rej` seeds 1–3) and
`run_seeds_6_10.sh` (the rest). Two reruns there of `lease` seed 1, on different days, matched the
original `actions.jsonl` and `events.jsonl` byte for byte (`results/repro_check/`). Pinned packages in `requirements.txt`. Models, both
4-bit MLX conversions from Hugging Face:
`mlx-community/Qwen2.5-7B-Instruct-4bit` revision `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` and
`mlx-community/Qwen2.5-3B-Instruct-4bit` revision `4f83f8f146fdf28b512a06562b671d7af4fab457` and
`mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` revision `241a666dad6cb93c8ff213d39a7f34a36bf26db4`
(Llama 3.1 Community License). The Llama and `orch_rx` cells ran on the M5 Max with `run_e1.sh`,
which also reran `orch` seed 1 and matched its committed logs (`results/repro_check/`).
`llama3.1-8b-q4/lease/seed3` first stopped on a rebalancing move to a drive number beyond the cluster,
which `LeaseManager.check` looked up before the cluster validated it; the check now leaves such a move
to the cluster (logged `invalid`, as in every other design), a rerun of `none/rules_lease/seed1`
under the corrected code matched its committed logs byte for byte, and the cell was rerun.

## Reproduce

Rebuild the derived inputs from the raw data (optional; `data/` already holds them):

```text
cd data_prep && ./download.sh ../raw
python prep_azure.py ../raw/azure_blob_2020.csv.bz2 ../data 512
python prep_backblaze.py ../raw/backblaze_Q1_2025.zip ../data
```

One cell, then the whole grid (about 18 minutes per 7B cell; the rule controllers take seconds):

```text
cd sim
python run.py --arch rules --seed 1
python run.py --arch lease --seed 1 --model <path to Qwen2.5-7B-Instruct-4bit> --model-key qwen2.5-7b-q4
cd .. && ./run_all.sh python <qwen7b path> <qwen3b path>
./run_e1.sh python <qwen7b path> <llama8b path> 5     # Llama-3.1-8B and orch_rx cells
# Llama-3.1-8B Blackboard + leases with a 1024-token cap (external review R2), seeds 1-3:
(cd sim && for s in 1 2 3; do python run.py --arch lease --seed $s --model <llama8b path> --model-key llama3.1-8b-q4 --tag _cap1024 --max-tokens 1024; done)
python analysis/replay_pg152.py all > results/replay_pg152.txt   # seed-7 replay (rule controllers, seconds)
```

Tables and the conflict cross-check:

```text
python analysis/make_tables.py
python analysis/make_tex.py
python analysis/call_audit.py
python analysis/log_checks.py
python analysis/conflicts.py
python analysis/repair_idle.py
```

Greedy decoding makes a model cell deterministic for a given MLX build and machine; another GPU
or MLX version can change individual replies.
