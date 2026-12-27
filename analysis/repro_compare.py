"""Compare the cross-machine rerun in results/repro_check/ with the original cell.

Prints SHA-256 of the action and event logs of both runs and the fields of calls.jsonl that differ.
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
A = os.path.join(R, "qwen2.5-7b-q4", "lease", "seed1")
B = os.path.join(R, "repro_check", "lease_seed1_m5max")

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

for f in ("actions.jsonl", "events.jsonl"):
    a, b = sha(os.path.join(A, f)), sha(os.path.join(B, f))
    print(f, "identical" if a == b else "DIFFERENT", a[:16], b[:16])
ca = [json.loads(l) for l in open(os.path.join(A, "calls.jsonl"))]
cb = [json.loads(l) for l in open(os.path.join(B, "calls.jsonl"))]
keys = sorted({k for x, y in zip(ca, cb) for k in x if x[k] != y.get(k)})
print("calls:", len(ca), len(cb), "differing fields:", keys)
