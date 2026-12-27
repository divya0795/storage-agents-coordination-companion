"""Reduce Backblaze Drive Stats Q1 2025 to failure records and per-model drive-days.

Usage: python prep_backblaze.py <backblaze_Q1_2025.zip> <out_dir>
Writes bb_failures.csv (date, model, capacity_bytes) and bb_models.csv
(model, capacity_bytes, drive_days, failures, afr_pct). AFR = failures / drive_days * 365 * 100.
"""
import sys, zipfile, io
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
cols = ["date", "model", "capacity_bytes", "failure"]
fails, days = [], {}
with zipfile.ZipFile(src) as z:
    names = sorted(n for n in z.namelist() if n.endswith(".csv") and "/." not in n and "__MACOSX" not in n)
    for n in names:
        df = pd.read_csv(io.BytesIO(z.read(n)), usecols=cols)
        g = df.groupby(["model", "capacity_bytes"]).size()
        for k, v in g.items():
            days[k] = days.get(k, 0) + int(v)
        fails.append(df[df.failure == 1][["date", "model", "capacity_bytes"]])
f = pd.concat(fails).sort_values(["date", "model"]).reset_index(drop=True)
f.to_csv(f"{out}/bb_failures.csv", index=False)
m = pd.DataFrame([(k[0], k[1], v) for k, v in days.items()], columns=["model", "capacity_bytes", "drive_days"])
fc = f.groupby(["model", "capacity_bytes"]).size().rename("failures").reset_index()
m = m.merge(fc, on=["model", "capacity_bytes"], how="left").fillna({"failures": 0})
m["failures"] = m.failures.astype(int)
m["afr_pct"] = (m.failures / m.drive_days * 365 * 100).round(4)
m.sort_values("drive_days", ascending=False).to_csv(f"{out}/bb_models.csv", index=False)
print(f"files={len(names)} failures={len(f)} models={len(m)} drive_days={m.drive_days.sum()}")
