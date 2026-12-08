#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 || ( $1 != smoke && $1 != pilot ) ]]; then
  echo "Usage: bash run.sh {smoke|pilot} DATA_DIR NEW_OUTPUT_DIR [HALO_CHECKOUT]" >&2
  exit 2
fi

mode=$1
data=$(cd -- "$2" && pwd -P)
output=$(realpath -m -- "$3")
recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
halo_root=$(cd -- "${4:-$recipe_dir/../..}" && pwd -P)
case "$output/" in
  "$halo_root/"*) echo "The output directory must be outside the Halo checkout" >&2; exit 2 ;;
esac

mkdir -- "$output"
eval_data="$data/dev.jsonl"
eval_args=()
train_args=()
if [[ $mode == smoke ]]; then
  head -n 8 "$eval_data" > "$output/smoke.jsonl"
  eval_data="$output/smoke.jsonl"
  eval_args=(--seeds 17)
  train_args=(--smoke)
fi

python "$recipe_dir/evaluate.py" --data "$eval_data" "${eval_args[@]}" --output "$output/base-dev.json"
python "$recipe_dir/train.py" --data-dir "$data" --output-dir "$output/training" \
  --halo-root "$halo_root" "${train_args[@]}"
adapter="$output/training/$(< "$output/training/adapter_path.txt")"
python "$recipe_dir/evaluate.py" --data "$eval_data" "${eval_args[@]}" --adapter "$adapter" \
  --output "$output/adapter-dev.json"
