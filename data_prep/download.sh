#!/usr/bin/env bash
# Fetch the two public raw datasets (about 1.9 GB) into $1 (default ./raw) and check them.
#   Azure Functions Blob Access Trace 2020 (CC-BY 4.0), Romero et al., SoCC 2021.
#   Backblaze Drive Stats, Q1 2025 (free use with attribution to Backblaze; not for resale).
set -euo pipefail
D=${1:-raw}; mkdir -p "$D"; cd "$D"
curl -sSL -o azure_blob_2020.csv.bz2 \
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-blob-2020/azurefunctions_dataset2020_azurefunctions-accesses-2020.csv.bz2
curl -sSL -o backblaze_Q1_2025.zip \
  https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q1_2025.zip
shasum -a 256 -c ../data/raw_sha256.txt
