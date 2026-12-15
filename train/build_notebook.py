"""Write train/kaggle_train.ipynb from the cells below.

The notebook is generated so it stays reviewable as plain Python and so it
can be executed end to end on a CPU (SMOKE mode, a tiny random model) to
check every command before spending GPU time:
  python train/build_notebook.py
  jupyter nbconvert --to notebook --execute train/kaggle_train.ipynb --output /tmp/smoke.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "kaggle_train.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# Hinglish text-to-SQL: train and evaluate on a free Kaggle GPU

This notebook runs the parts of the project that need a GPU:

1. Score the base model (Qwen2.5-Coder-1.5B-Instruct) on the dev, test and free-form sets, with and without value hints.
2. Fine-tune it with LoRA on the kirana training split, three times with different seeds.
3. Score each fine-tuned model the same way and write mean and spread to `results/`.
4. Merge the adapter picked on the dev set, export it to ONNX for the browser demo and, if you want, to GGUF for Ollama.

Settings: Accelerator **GPU T4**, Internet **on**. Everything runs on Kaggle's free tier.

On a machine without a GPU the notebook switches to SMOKE mode: the same steps on a tiny random model with a few training steps. That only checks that the commands work; its scores mean nothing."""),
    ("code", """import json, os, subprocess, sys
from pathlib import Path

import torch

GPU = torch.cuda.is_available()
SMOKE = not GPU

REPO_URL = "https://github.com/ayushj0208/hinglish-text-to-sql"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
NAME = "kirana-1.5b"
SEEDS = [1, 2, 3]
EVAL_FILES = ["data/kirana/dev.jsonl", "data/kirana/test.jsonl", "data/kirana/freeform_claude.jsonl"]

# Optional steps. HF_REPO uploads the ONNX export (private) so the demo can load it.
EXPORT_ONNX = True
EXPORT_GGUF = False
HF_REPO = None  # for example "your-name/hinglish-sql-1.5b-onnx"

TRAIN_FLAGS = ["--epochs", "2", "--batch-size", "2", "--grad-accum", "8", "--hints-prob", "0.5", "--save-steps", "50"]
EVAL_FLAGS = []
if GPU:
    TRAIN_FLAGS += ["--fp16", "--gradient-checkpointing"]
if SMOKE:
    BASE_MODEL, NAME, SEEDS = "runs/tiny-model", "smoke", [1]
    TRAIN_FLAGS = ["--max-steps", "5", "--batch-size", "2", "--grad-accum", "1", "--hints-prob", "0.5", "--save-steps", "5"]
    EVAL_FLAGS = ["--limit", "3"]
print("GPU:", torch.cuda.get_device_name(0) if GPU else "none, running in SMOKE mode")


def run(*args, env=None):
    cmd = [str(a) for a in args]
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    lines = proc.stdout.splitlines()
    print("\\n".join(lines[-25:]))
    if proc.returncode:
        raise RuntimeError(f"command failed with exit code {proc.returncode}")
    return proc.stdout"""),
    ("md", "## Get the code and check the data\n\nThe tests rebuild the database and the dataset and check they match the committed files."),
    ("code", """here = Path.cwd()
root = next((p for p in [here, *here.parents] if (p / "hinglish_sql").is_dir()), None)
if root is None:
    root = Path("hinglish-text-to-sql").resolve()
    if not root.exists():
        run("git", "clone", "--depth", "1", REPO_URL)
os.chdir(root)
sys.path.insert(0, str(root))
run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-train.txt", "pytest")
run(sys.executable, "-m", "pytest", "-q", "tests")
Path("results").mkdir(exist_ok=True)
if SMOKE and not Path(BASE_MODEL).exists():
    run(sys.executable, "train/make_tiny_model.py", "--out", BASE_MODEL)"""),
    ("md", "## Prompt length with the real tokenizer\n\nThe schema with three example rows per table is in every prompt. This is the number to check against the model's context and the training `--max-length` (2048)."),
    ("code", """from transformers import AutoTokenizer
from hinglish_sql.evaluate import Context, load_jsonl
from hinglish_sql.prompt import build_messages

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
ctx = Context(Path("data"), use_hints=True)
lengths = []
for ex in load_jsonl("data/kirana/train.jsonl"):
    msgs = build_messages(ctx.schema("kirana"), ex["question"], ctx.today("kirana"), ctx.hints("kirana", ex["question"]))
    text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex["sql"]}], tokenize=False)
    lengths.append(len(tok(text)["input_ids"]))
lengths.sort()
stats = {"median": lengths[len(lengths) // 2], "max": lengths[-1], "n": len(lengths)}
print(stats)
Path(f"results/{NAME}-prompt-tokens.json").write_text(json.dumps(stats) + "\\n")"""),
    ("md", "## 1. Base model, before fine-tuning"),
    ("code", """def evaluate(run_name, model, adapter=None, hints=False):
    args = [sys.executable, "eval/run_eval.py", "--predictor", "hf", "--model", model, "--name", run_name, "--data", *EVAL_FILES, *EVAL_FLAGS]
    if adapter:
        args += ["--adapter", adapter]
    if hints:
        args.append("--hints")
    run(*args)


evaluate(f"{NAME}-base", BASE_MODEL)
evaluate(f"{NAME}-base-hints", BASE_MODEL, hints=True)"""),
    ("md", "## 2. Fine-tune, one run per seed\n\nHalf of the training prompts get value hints, so one model can be used with or without them."),
    ("code", """for seed in SEEDS:
    out = f"runs/{NAME}-seed{seed}"
    if Path(out, "adapter").exists():
        print("already trained:", out)
        continue
    run(sys.executable, "train/train_lora.py", "--model", BASE_MODEL,
        "--train-files", "data/kirana/train.jsonl", "--eval-file", "data/kirana/dev.jsonl",
        "--output-dir", out, "--seed", seed, *TRAIN_FLAGS)
    print(json.loads(Path(out, "log_history.json").read_text())[-3:])"""),
    ("md", "## 3. Score the fine-tuned models"),
    ("code", """for seed in SEEDS:
    adapter = f"runs/{NAME}-seed{seed}/adapter"
    evaluate(f"{NAME}-lora-seed{seed}", BASE_MODEL, adapter)
    evaluate(f"{NAME}-lora-hints-seed{seed}", BASE_MODEL, adapter, hints=True)

tables = {
    "base": [f"eval/results/{NAME}-base"],
    "base-hints": [f"eval/results/{NAME}-base-hints"],
    "lora": [f"eval/results/{NAME}-lora-seed{s}" for s in SEEDS],
    "lora-hints": [f"eval/results/{NAME}-lora-hints-seed{s}" for s in SEEDS],
}
for label, dirs in tables.items():
    print("\\n##", label)
    run(sys.executable, "eval/aggregate.py", *dirs, "--out", f"results/{NAME}-{label}.md")"""),
    ("md", "## 4. Pick one model on the dev set, merge and export\n\nThe pick uses dev accuracy only, so the test numbers above stay an honest estimate."),
    ("code", """def dev_score(seed):
    summary = json.loads(Path(f"eval/results/{NAME}-lora-hints-seed{seed}/summary.json").read_text())
    return summary["results"]["data/kirana/dev.jsonl"]["execution_accuracy"]

best = max(SEEDS, key=dev_score)
print("picked seed", best, "dev accuracy", dev_score(best))
merged = f"runs/{NAME}-merged"
run(sys.executable, "train/merge_adapter.py", "--base", BASE_MODEL, "--adapter", f"runs/{NAME}-seed{best}/adapter", "--out", merged)
evaluate(f"{NAME}-merged-hints", merged, hints=True)"""),
    ("code", """if EXPORT_ONNX:
    libs = Path("export-libs").resolve()
    if not libs.exists():
        run(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", libs, "-r", "requirements-export.txt")
    env = {**os.environ, "PYTHONPATH": str(libs)}
    run(sys.executable, "train/export_onnx.py", "--model", merged, "--out", f"runs/{NAME}-onnx", env=env)"""),
    ("code", """if EXPORT_GGUF:
    if not Path("llama.cpp").exists():
        run("git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp")
    run(sys.executable, "-m", "pip", "install", "-q", "-r", "llama.cpp/requirements/requirements-convert_hf_to_gguf.txt")
    run(sys.executable, "llama.cpp/convert_hf_to_gguf.py", merged, "--outtype", "q8_0", "--outfile", f"runs/{NAME}-q8_0.gguf")"""),
    ("code", """if HF_REPO and EXPORT_ONNX:
    from huggingface_hub import HfApi
    from kaggle_secrets import UserSecretsClient

    api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
    api.create_repo(HF_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path=f"runs/{NAME}-onnx", repo_id=HF_REPO)
    print(f"uploaded; the repo is private until you make it public. Demo: ?model={HF_REPO}")"""),
    ("md", "## 5. Take the results home\n\nDownload `results.zip` from the output panel. Commit `eval/results/*/summary.json` and `results/*.md` to the repository; the README tables are copied from those files."),
    ("code", """import shutil

keep = Path("results_export")
shutil.rmtree(keep, ignore_errors=True)
shutil.copytree("results", keep / "results")
for d in Path("eval/results").glob(f"{NAME}-*"):
    shutil.copytree(d, keep / "eval/results" / d.name)
for seed in SEEDS:
    shutil.copytree(f"runs/{NAME}-seed{seed}/adapter", keep / f"adapters/seed{seed}")
    shutil.copy(f"runs/{NAME}-seed{seed}/log_history.json", keep / f"adapters/seed{seed}/log_history.json")
print(shutil.make_archive("results", "zip", keep))"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in CELLS]
    nbf.validate(nb)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
