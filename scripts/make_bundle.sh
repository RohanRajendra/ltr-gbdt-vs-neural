#!/usr/bin/env bash
# Package the code and data for Colab and Kaggle.
#   data/kaggle/<dataset>/  Kaggle dataset folders: gzipped data, ltr_layout.txt (where the
#                           files go under the data root), a flat code copy, CODE_VERSION
#   dist/code.zip           Colab: src/ltr, the run scripts and configs, repo layout
#   dist/data_<name>.zip    Colab: one data folder each (unzip into /content/data)
# Gzipping Yahoo and Istella-S the first time takes several minutes; later runs only refresh code.
set -euo pipefail
cd "$(dirname "$0")/.."

CODE=(src/ltr/__init__.py src/ltr/data.py src/ltr/metrics.py src/ltr/dasalc.py
      scripts/run_suite.py scripts/run_lgbm.py scripts/run_dasalc.py configs/suites.py)
VERSION="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- "${CODE[@]}" || echo -dirty) $(date '+%Y-%m-%d %H:%M')"

# make_ds <kaggle dataset name> <layout under the data root> <source text files...>
make_ds() {
  local name=$1 layout=$2 dir=data/kaggle/$1
  shift 2
  mkdir -p "$dir"
  for f in "$@"; do
    local gz="$dir/$(basename "$f").gz"
    if [ ! -s "$gz" ]; then
      echo "gzip $f -> $gz"
      gzip -c "$f" > "$gz.tmp" && mv "$gz.tmp" "$gz"
    fi
  done
  echo "$layout" > "$dir/ltr_layout.txt"
  cp "${CODE[@]}" "$dir/"
  echo "$VERSION" > "$dir/CODE_VERSION"
  [ -f "$dir/dataset-metadata.json" ] || printf '{"title": "%s", "id": "rohanrajendra12/%s", "licenses": [{"name": "other"}]}\n' \
      "$name" "$name" > "$dir/dataset-metadata.json"
}

R=data/raw
make_ds ltr-web30k-f1 MSLR-WEB30K/Fold1 $R/MSLR-WEB30K/Fold1/{train,vali,test}.txt
make_ds ltr-istella-full istella/full $R/istella/full/{train,test}.txt
make_ds ltr-yahoo-set1 yahoo $R/yahoo/set1.{train,valid,test}.txt &
make_ds ltr-istella-s istella-s/sample $R/istella-s/sample/{train,vali,test}.txt &
wait

mkdir -p dist
# Only our own files: dist/ also holds other jobs' outputs (e.g. Istella22).
rm -f dist/code.zip dist/data_web30k.zip dist/data_yahoo.zip dist/data_istella_s.zip dist/data_istella_full.zip
zip -q dist/code.zip "${CODE[@]}"
# Data zips: store only (the .gz files don't compress further); no code inside.
data_zip() {  # data_zip <zip name> <kaggle dataset name>
  (cd data/kaggle && zip -q -0 "$OLDPWD/dist/$1.zip" "$2/ltr_layout.txt" "$2"/*.gz)
}
data_zip data_web30k ltr-web30k-f1          # Colab A, C
data_zip data_yahoo ltr-yahoo-set1          # Colab B
data_zip data_istella_s ltr-istella-s       # Colab B
data_zip data_istella_full ltr-istella-full # Colab D (High-RAM)
echo "code version: $VERSION"
du -sh dist/code.zip dist/data_*.zip data/kaggle/*
