"""Export a merged model to ONNX in the folder layout transformers.js reads.

  python train/export_onnx.py --model runs/kirana-1.5b/merged --out runs/kirana-1.5b/onnx

The output folder holds config.json, the tokenizer files and onnx/ with:
  model.onnx            fp32
  model_quantized.onnx  8-bit weights   (dtype "q8" in transformers.js)
  model_q4.onnx         4-bit weights   (dtype "q4")
Upload the folder to a Hugging Face model repo and open the demo with
?model=<repo-id>.

The quantized files are written as single files, which works up to 2 GB
(a 1.5B model at 8 or 4 bits fits). Needs optimum-onnx[onnxruntime] and
onnx-ir; optimum-onnx pins transformers below 4.58, so run it in its own
environment (the Kaggle notebook does this).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]


def fix_config(folder: Path) -> None:
    """Make config.json and tokenizer_config.json readable by older loaders.

    transformers 5 writes the RoPE base under rope_parameters and the chat
    template to chat_template.jinja. Older readers look for rope_theta and
    for chat_template inside tokenizer_config.json.
    """
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text())
    rope = cfg.get("rope_parameters") or {}
    if "rope_theta" not in cfg and "rope_theta" in rope:
        cfg["rope_theta"] = rope["rope_theta"]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    tok_path = folder / "tokenizer_config.json"
    jinja = folder / "chat_template.jinja"
    if tok_path.exists() and jinja.exists():
        tok = json.loads(tok_path.read_text())
        tok.setdefault("chat_template", jinja.read_text())
        tok_path.write_text(json.dumps(tok, indent=2, ensure_ascii=False) + "\n")


def quantize(onnx_dir: Path, bits: list[str]) -> None:
    src = onnx_dir / "model.onnx"
    if "q8" in bits:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(src, onnx_dir / "model_quantized.onnx", weight_type=QuantType.QInt8)
    if "q4" in bits:
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        model = onnx.load(src)
        quantizer = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=True)
        quantizer.process()
        onnx.save_model(quantizer.model.model, onnx_dir / "model_q4.onnx")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="merged model folder")
    p.add_argument("--out", required=True)
    p.add_argument("--quantize", nargs="*", default=["q8", "q4"], choices=["q8", "q4"])
    args = p.parse_args()

    src = Path(args.model)
    out = Path(args.out)
    staging = out / "_staging"
    fixed = out / "_input"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, fixed)
    fix_config(fixed)

    subprocess.run(
        [sys.executable, "-m", "optimum.commands.optimum_cli", "export", "onnx",
         "--model", str(fixed), "--task", "text-generation-with-past", str(staging)],
        check=True,
    )
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True)
    for f in staging.iterdir():
        if f.name.startswith("model.onnx"):
            shutil.move(str(f), onnx_dir / f.name)
    for name in ["config.json", *TOKENIZER_FILES]:
        if (fixed / name).exists():
            shutil.copy(fixed / name, out / name)
    shutil.rmtree(staging)
    shutil.rmtree(fixed)
    quantize(onnx_dir, args.quantize)
    for f in sorted(onnx_dir.iterdir()):
        print(f"{f.relative_to(out)}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
