#!/usr/bin/env bash
set -euo pipefail

BASE=/home/bb/Fruit_reid_transformer/data
URL=${URL:-http://100.99.222.4:8765}
LOGDIR=/home/bb/Fruit_reid_transformer/outputs/downloads
mkdir -p "$BASE" "$LOGDIR"
cd "$BASE"

download_exact() {
  local NAME="$1"
  local SIZE="$2"
  while true; do
    echo "===== wget $NAME $(date '+%F %T') ====="
    wget -c -O "$NAME" "$URL/$NAME"
    local ACTUAL
    ACTUAL=$(stat -c %s "$NAME")
    if [ "$ACTUAL" = "$SIZE" ]; then
      echo "===== verified $NAME size=$ACTUAL ====="
      return 0
    fi
    echo "===== size mismatch $NAME actual=$ACTUAL expected=$SIZE; retry in 60s ====="
    sleep 60
  done
}

echo "===== safe local http dataset pull start $(date '+%F %T') ====="

download_exact market1501.tar.gz 108945322
[ -d market1501 ] || tar -xzf market1501.tar.gz
find market1501 -maxdepth 2 -type f | wc -l | awk '{print "market_files",$1}'

download_exact PRAI-1581.tar.gz 68443759
[ -d PRAI-1581 ] || tar -xzf PRAI-1581.tar.gz
find PRAI-1581 -maxdepth 3 -type f | wc -l | awk '{print "prai_files",$1}'

download_exact VRAI-20260615T152550Z-3-001.zip 1575205778
mkdir -p VRAI
if [ ! -f VRAI/VRAI/train_annotation.pkl ]; then
  unzip -oq VRAI-20260615T152550Z-3-001.zip -d VRAI
fi
cd VRAI/VRAI
[ -d images_train ] || tar -xf images_train.tar
[ -d images_dev ] || tar -xf images_dev.tar
cd "$BASE"
find VRAI -maxdepth 3 -type f | wc -l | awk '{print "vrai_files",$1}'

echo "===== safe local http dataset pull end $(date '+%F %T') ====="
