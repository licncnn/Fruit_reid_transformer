#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 '<SealID one-time download URL>'" >&2
  exit 2
fi

URL="$1"
REPO=/root/Fruit_reid_transformer
ROOT=$REPO/data/adafreq_wildlife/SealID
MANIFEST=$REPO/data/adafreq_wildlife/manifests/sealid_seed42_linux_self_removal.json

source /root/fruit_reid_venv_cloud/bin/activate
mkdir -p "$ROOT" "$(dirname "$MANIFEST")"

python - <<PY
from wildlife_datasets import datasets
root = r"$ROOT"
url = r"""$URL"""
datasets.SealID.get_data(root=root, force=True, url=url)
ds = datasets.SealID(root=root, check_files=False)
print("seal_rows", len(ds.df))
print("seal_ids", ds.df["identity"].nunique())
PY

cd "$REPO"
python scripts/build_wildlife_manifest.py \
  --dataset SealID \
  --root "$ROOT" \
  --domain seal \
  --seed 42 \
  --train-ratio 0.7 \
  --gallery-shots 1 \
  --eval-protocol self_removal \
  --out "$MANIFEST"

echo "SealID manifest: $MANIFEST"
