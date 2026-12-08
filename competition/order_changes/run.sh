#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ( $1 != smoke && $1 != pilot ) ]]; then
  echo "Usage: bash run.sh {smoke|pilot} NEW_OUTPUT_DIR [HALO_CHECKOUT]" >&2
  exit 2
fi

mode=$1
recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
halo_root=$(cd -- "${3:-$recipe_dir/../..}" && pwd -P)
output=$(realpath -m -- "$2")
case "$output/" in
  "$halo_root/"*) echo "The output directory must be outside the Halo checkout" >&2; exit 2 ;;
esac
if [[ ! -f "$halo_root/scripts/training/sft.py" ]]; then
  echo "Missing the Halo SFT entry point in $halo_root" >&2
  exit 2
fi

mkdir -- "$output"
python "$recipe_dir/data.py" --output-dir "$output/data"
eval_data="$output/data/dev.jsonl"
eval_args=()
train_args=()
if [[ $mode == smoke ]]; then
  head -n 8 "$eval_data" > "$output/smoke.jsonl"
  eval_data="$output/smoke.jsonl"
  eval_args=(--seeds 17)
  train_args=(--smoke)
fi

python "$recipe_dir/evaluate.py" --data "$eval_data" "${eval_args[@]}" --output "$output/base-dev.json"
python "$recipe_dir/train.py" --data-dir "$output/data" --output-dir "$output/training" \
  --halo-root "$halo_root" "${train_args[@]}"
adapter="$output/training/$(< "$output/training/adapter_path.txt")"
python "$recipe_dir/evaluate.py" --data "$eval_data" "${eval_args[@]}" --adapter "$adapter" \
  --output "$output/adapter-dev.json"
