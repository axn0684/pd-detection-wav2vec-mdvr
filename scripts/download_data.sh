#!/usr/bin/env bash
# Download MDVR-KCL from the authors' Zenodo record (CC-BY-4.0) and verify its checksum.
# Usage: bash scripts/download_data.sh [target_dir]   (default: mdvr-kcl-dataset)
set -euo pipefail

DEST="${1:-mdvr-kcl-dataset}"
URL="https://zenodo.org/api/records/2867216/files/26_29_09_2017_KCL.zip/content"
MD5="98c51bdd2b092b93f8bb038dea4505fa"
ZIP="$DEST/26_29_09_2017_KCL.zip"

mkdir -p "$DEST"
if [ ! -f "$ZIP" ]; then
    echo "Downloading MDVR-KCL (~606 MB) ..."
    curl -fL -o "$ZIP" "$URL"
fi
echo "$MD5  $ZIP" | md5sum -c -
unzip -qn "$ZIP" -d "$DEST"
echo "Extracted to $DEST/26-29_09_2017_KCL"
