#!/usr/bin/env bash
# Download raw Borg 2019 cluster trace data from Google Cloud Storage.
# Target: ~3-5 GB (compressed) by downloading a limited number of shards per cell.
#
# Usage:
#   bash scripts/download_data.sh
#   BORG_CELLS="b,c" BORG_SHARDS=5 bash scripts/download_data.sh
#
# Environment variables:
#   BORG_RAW_DIR  – download destination (default: ~/Documents/borg_data)
#   BORG_CELLS    – comma-separated cell list (default: b)
#   BORG_SHARDS   – number of shards to download per data type (default: 3)
#   BORG_SHARD_START – starting shard index (default: 0)

set -euo pipefail

RAW_DIR="${BORG_RAW_DIR:-$HOME/Documents/borg_data}"
CELLS_CSV="${BORG_CELLS:-b}"
SHARD_COUNT="${BORG_SHARDS:-3}"
SHARD_START="${BORG_SHARD_START:-0}"

# Split comma-separated cells into an array
IFS=',' read -ra CELLS <<< "$CELLS_CSV"

echo "=== Borg 2019 Data Downloader ==="
echo "Target directory : ${RAW_DIR}"
echo "Cells            : ${CELLS[*]}"
echo "Shards per type  : ${SHARD_COUNT} (starting from ${SHARD_START})"
echo ""

mkdir -p "${RAW_DIR}/events" "${RAW_DIR}/usage" "${RAW_DIR}/machines"

for cell in "${CELLS[@]}"; do
    cell=$(echo "$cell" | tr -d ' ')
    echo "-----------------------------------------------"
    echo "Downloading cell ${cell} (${SHARD_COUNT} shards per type) ..."

    for i in $(seq "$SHARD_START" $((SHARD_START + SHARD_COUNT - 1))); do
        shard=$(printf "%012d" "$i")

        echo "  -> instance_events shard ${shard}"
        gsutil cp "gs://clusterdata_2019_${cell}/instance_events-${shard}.json.gz" \
            "${RAW_DIR}/events/" 2>&1 | tail -1

        echo "  -> instance_usage shard ${shard}"
        gsutil cp "gs://clusterdata_2019_${cell}/instance_usage-${shard}.json.gz" \
            "${RAW_DIR}/usage/" 2>&1 | tail -1

        echo "  -> machine_events shard ${shard}"
        gsutil cp "gs://clusterdata_2019_${cell}/machine_events-${shard}.json.gz" \
            "${RAW_DIR}/machines/" 2>&1 | tail -1 || echo "    (shard not found, skipping)"
    done

    echo "  Done: cell ${cell}"
done

echo ""
echo "=== Download complete ==="
du -sh "${RAW_DIR}"
