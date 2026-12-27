"""Reduce the Azure Functions blob-access trace to hourly per-placement-group load.

Usage: python prep_azure.py <azure_blob_2020.csv.bz2> <out_dir> [n_pgs=512]
Each blob name is hashed (SipHash, fixed key) to one of n_pgs placement groups.
Writes pg_hourly.csv.gz (hour, pg, read_ops, write_ops, read_bytes, write_bytes) where hour
counts from the first full hour of the trace, and pg_sizes.csv (pg, unique_blobs,
unique_bytes): the sum of the largest observed size of each distinct blob in the group.
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
n_pgs = int(sys.argv[3]) if len(sys.argv) > 3 else 512
KEY = "idea4001-pg-map0"  # 16 bytes, fixed so the mapping is reproducible
acc, sizes, t0, rows = [], [], None, 0
for ch in pd.read_csv(src, usecols=["Timestamp", "AnonBlobName", "BlobBytes", "Read", "Write"],
                      chunksize=2_000_000, compression="bz2"):
    rows += len(ch)
    ch = ch.dropna(subset=["Timestamp", "AnonBlobName"])
    ch["BlobBytes"] = ch.BlobBytes.fillna(0.0)
    pg = (pd.util.hash_array(ch.AnonBlobName.values.astype(str), hash_key=KEY) % n_pgs).astype(np.int32)
    ch = ch.assign(pg=pg)
    if t0 is None:
        t0 = int(ch.Timestamp.min())
    ch["hour"] = ((ch.Timestamp - t0) // 3_600_000).astype(np.int64)
    rd = ch.Read.astype(str).str.lower().eq("true")
    wr = ch.Write.astype(str).str.lower().eq("true")
    ch["read_ops"] = rd.astype(np.int64); ch["write_ops"] = wr.astype(np.int64)
    ch["read_bytes"] = np.where(rd, ch.BlobBytes, 0.0); ch["write_bytes"] = np.where(wr, ch.BlobBytes, 0.0)
    acc.append(ch.groupby(["hour", "pg"])[["read_ops", "write_ops", "read_bytes", "write_bytes"]].sum())
    sizes.append(ch.groupby("AnonBlobName").agg(pg=("pg", "first"), b=("BlobBytes", "max")))
    print(f"rows={rows}", file=sys.stderr, flush=True)
h = pd.concat(acc).groupby(level=[0, 1]).sum().reset_index()
# t0 may not be the global minimum if the file is unsorted; shift so the first hour is 0
h["hour"] -= h.hour.min()
h.to_csv(f"{out}/pg_hourly.csv.gz", index=False, compression="gzip")
s = pd.concat(sizes).reset_index().groupby("AnonBlobName").agg(pg=("pg", "first"), b=("b", "max"))
ps = s.groupby("pg").agg(unique_blobs=("b", "size"), unique_bytes=("b", "sum")).reindex(range(n_pgs), fill_value=0)
ps.index.name = "pg"; ps.reset_index().to_csv(f"{out}/pg_sizes.csv", index=False)
print(f"rows={rows} hours={h.hour.max()+1} pgs_with_traffic={h.pg.nunique()} blobs={len(s)}")
