# Cross-machine reproducibility check

`lease_seed1_m5max/` is a rerun of the 7B Blackboard + leases cell, seed 1, made on the second
machine (Apple M5 Max, 36 GB, the same MLX 0.29.3 / mlx-lm 0.29.1 and model files) on 2026-12-23,
side by side with four other cells (`run_parallel.sh`). The original run is
`../qwen2.5-7b-q4/lease/seed1/` (Apple M3 Pro, 18 GB).

| File | Original (M3 Pro) SHA-256 | Rerun (M5 Max) SHA-256 |
|---|---|---|
| `actions.jsonl` | `9dbc2a773a5886fb5b9455b8be3086eb7c33783f687318888dff5589f4c86cef` | `9dbc2a773a5886fb5b9455b8be3086eb7c33783f687318888dff5589f4c86cef` |
| `events.jsonl` | `035d017388cce72ae0c6c24d9ed8f7bc9d02ab355c18dcfc7298fc3a4bc43bf8` | `035d017388cce72ae0c6c24d9ed8f7bc9d02ab355c18dcfc7298fc3a4bc43bf8` |

`calls.jsonl` differs only in the per-call wall-clock field `seconds`: all 296 calls have
identical prompts, replies, parsed JSON and token counts. Check it with:

```text
python analysis/repro_compare.py
```

## Second check (2026-12-24)

`run_seeds_6_10.sh` reran the same cell into a fresh temporary directory on the M5 Max on
2026-12-24, in parallel with the 37 cells for seeds 4–10, and compared its action and event logs with
the committed run byte for byte (`cmp`). It printed `CHECK PASSED`; the checksums it recorded are in
`repro_check_sha256_run2.txt` (temporary directory shown as `<fresh-tmpdir>/`) and equal the ones
above. The rerun's files were not kept, since they are identical to the committed run.

## Third check (2026-12-24, revision experiments)

`run_e1.sh` reran the 7B Orchestrator cell, seed 1, into a fresh temporary directory on the M5 Max
on 2026-12-24, in parallel with the 22 revision cells (Llama-3.1-8B on four designs, and the
repair-exempt orchestrator `orch_rx` on 10 seeds). It compared the action and event logs with the
committed run byte for byte (`cmp`) and printed `CHECK PASSED`; the checksums are in
`repro_check_sha256_e1.txt`. The rerun's files were not kept.

## Fix check (2026-12-25, lease-manager drive-number fix)

`LeaseManager.check` in `sim/coord.py` now leaves a move to a drive number beyond the cluster to the
cluster, which logs it `invalid` (the Llama Blackboard + leases seed-3 cell had crashed on one). To
show the fix changes no earlier run, the rule loop `rules_lease`, seed 1, was rerun on the M3 Pro
into a fresh temporary directory under the current code (which also carries the `--max-tokens`
option, default 256). Its action, event and operation logs match the committed run byte for byte;
the checksums are in `repro_check_sha256_fix.txt`. Rule runs make no model calls, so anyone can
repeat this check in a few seconds:

```
cd sim && python run.py --arch rules_lease --seed 1 --out /tmp/fixcheck
shasum -a 256 /tmp/fixcheck/none/rules_lease/seed1/*.jsonl ../results/none/rules_lease/seed1/{actions,events,ops}.jsonl
```
