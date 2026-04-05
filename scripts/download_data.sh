#!/usr/bin/env bash
# Download the GNS WaterRamps dataset from geoelements/gns releases.
# Usage: bash scripts/download_data.sh [output_dir]

set -euo pipefail

OUTPUT_DIR="${1:-data/raw/WaterRamps}"
mkdir -p "$OUTPUT_DIR"

BASE_URL="https://huggingface.co/datasets/geoelements/WaterRamps/resolve/main"

echo "Downloading WaterRamps dataset to $OUTPUT_DIR ..."

for SPLIT in train valid test; do
    URL="${BASE_URL}/${SPLIT}.npz"
    DEST="${OUTPUT_DIR}/${SPLIT}.npz"
    if [ -f "$DEST" ]; then
        echo "  $SPLIT.npz already exists, skipping."
    else
        echo "  Downloading $SPLIT.npz ..."
        curl -L --progress-bar -o "$DEST" "$URL"
    fi
done

METADATA_URL="${BASE_URL}/metadata.json"
METADATA_DEST="${OUTPUT_DIR}/metadata.json"
if [ -f "$METADATA_DEST" ]; then
    echo "  metadata.json already exists, skipping."
else
    echo "  Downloading metadata.json ..."
    curl -L --progress-bar -o "$METADATA_DEST" "$METADATA_URL"
fi

echo "Done. Dataset in: $OUTPUT_DIR"
