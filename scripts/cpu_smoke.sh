#!/usr/bin/env bash
# Checks the whole pipeline on CPU with a tiny random model, in about ten
# minutes: train, merge, evaluate, export to ONNX, and run the exported model
# through the demo's own JavaScript. The scores it prints say the plumbing
# works, nothing about how good a real model is.
#
#   bash scripts/cpu_smoke.sh [out-dir]
#
# Needs requirements-train.txt installed, and for the ONNX step the export
# libraries from requirements-export.txt in ./export-libs (see the README).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/smoke}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

python train/make_tiny_model.py --out "$OUT/tiny-model"

python train/train_lora.py --model "$OUT/tiny-model" \
  --train-files data/kirana/train.jsonl --eval-file data/kirana/dev.jsonl \
  --output-dir "$OUT/train" --max-steps 60 --batch-size 4 --grad-accum 1 \
  --save-steps 30 --logging-steps 10 --lr 2e-3 --hints-prob 0.5

python - "$OUT/memorize.jsonl" <<'PY'
import json, sys
ids = {"kirana-0000", "kirana-0011", "kirana-0033", "kirana-0055", "kirana-0066", "kirana-0088"}
with open("data/kirana/train.jsonl") as src, open(sys.argv[1], "w") as dst:
    for line in src:
        if json.loads(line)["id"] in ids:
            dst.write(line)
PY

python train/train_lora.py --model "$OUT/tiny-model" --train-files "$OUT/memorize.jsonl" \
  --output-dir "$OUT/memorize" --max-steps 600 --batch-size 6 --grad-accum 1 \
  --lr 1e-2 --rank 64 --alpha 64 --dropout 0 --save-steps 10000 --logging-steps 100

python eval/run_eval.py --predictor hf --model "$OUT/tiny-model" --adapter "$OUT/memorize/adapter" \
  --data "$OUT/memorize.jsonl" --name memorize --out-dir "$OUT"

python train/merge_adapter.py --base "$OUT/tiny-model" --adapter "$OUT/memorize/adapter" --out "$OUT/memorize-merged"
python eval/run_eval.py --predictor hf --model "$OUT/memorize-merged" \
  --data "$OUT/memorize.jsonl" --name memorize-merged --out-dir "$OUT"

if [ -d export-libs ]; then
  PYTHONPATH=export-libs python train/export_onnx.py --model "$OUT/memorize-merged" --out "$OUT/memorize-onnx"
  (cd web && TINY_ONNX_MODEL="$OUT/memorize-onnx" \
     EXPECTED_RECORDS="$OUT/memorize-merged/memorize.records.jsonl" npx vitest run test/generate.test.js)
else
  echo "export-libs not found, skipping the ONNX and transformers.js check"
fi
