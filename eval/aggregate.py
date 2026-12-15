"""Combine eval runs (for example three training seeds) into one table.

  python eval/aggregate.py eval/results/kirana-1.5b-seed* --out eval/results/kirana-1.5b.md

Prints execution accuracy per data file as mean and standard deviation over
the runs, with the number of runs, and writes the same as Markdown.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(run_dirs: list[Path]) -> dict[str, list[float]]:
    by_file: dict[str, list[float]] = {}
    for d in run_dirs:
        summary = json.loads((d / "summary.json").read_text())
        for name, res in summary["results"].items():
            by_file.setdefault(name, []).append(res["execution_accuracy"])
    return by_file


def table(by_file: dict[str, list[float]]) -> str:
    lines = ["| Data | Runs | Execution accuracy |", "|---|---|---|"]
    for name, scores in by_file.items():
        mean = statistics.mean(scores)
        spread = f" (sd {statistics.stdev(scores):.1%})" if len(scores) > 1 else ""
        lines.append(f"| {name} | {len(scores)} | {mean:.1%}{spread} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    text = table(load(args.runs))
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
