"""Run the reproducible RecoverAI evaluation and optionally save its JSON output."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluate import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10000, help="Synthetic rows per evaluation seed (minimum 100)")
    parser.add_argument("--output", type=Path, help="Write results to this JSON file instead of stdout")
    args = parser.parse_args()
    if args.rows < 100:
        parser.error("--rows must be at least 100 for stratified five-fold evaluation")

    results = run(n=args.rows)
    rendered = json.dumps(results, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Evaluation results written to {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
