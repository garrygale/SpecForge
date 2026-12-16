#!/usr/bin/env python3
"""The acceptance benchmarks' prompts as single-turn chat data.

``check_acceptance.py`` renders every problem as one user turn. This writes the
same text, problem by problem, to one JSONL file per benchmark in the form the
training data pipeline and ``scripts/regen_responses.py`` read::

    {"id": "humaneval:HumanEval/0", "source": "humaneval",
     "task_id": "HumanEval/0",
     "conversations": [{"role": "user", "content": "..."}]}

The problems keep the evaluator's order; ``--universal-prefix`` and the
``--*-path`` options mean what they mean there.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

BENCHMARKS = ("humaneval", "gsm8k", "math500", "mbpp")
DATA_FILES = {
    "humaneval": "human-eval-v2-20210705.jsonl",
    "gsm8k": "gsm8k_test.jsonl",
    "math500": "math500-test.jsonl",
    "mbpp": "sanitized-mbpp.json",
}


def main(argv=None) -> int:
    inference = os.path.join(_ROOT, "inference")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--benchmark", default="all", choices=BENCHMARKS + ("all",))
    for name in BENCHMARKS:
        add(f"--{name}-path", default=os.path.join(inference, DATA_FILES[name]))
    add("--universal-prefix", default="")
    add(
        "--max-problems",
        type=int,
        default=None,
        help="only the first N problems of each benchmark",
    )
    add("--out-dir", default=os.path.join("outputs", "eval_prompts"))
    args = parser.parse_args(argv)

    from inference.acceptance import load_problems

    os.makedirs(args.out_dir, exist_ok=True)
    wanted = BENCHMARKS if args.benchmark == "all" else (args.benchmark,)
    missing = []
    for name in wanted:
        path = getattr(args, f"{name}_path")
        if not os.path.exists(path):
            missing.append(f"{name}: no data file at {path}")
            continue
        problems = load_problems(
            name,
            args.humaneval_path,
            gsm8k_path=args.gsm8k_path,
            math500_path=args.math500_path,
            mbpp_path=args.mbpp_path,
            universal_prefix=args.universal_prefix,
        )
        if args.max_problems is not None:
            problems = problems[: args.max_problems]
        rows = [
            {
                "id": f"{name}:{problem['task_id']}",
                "source": name,
                "task_id": str(problem["task_id"]),
                "conversations": [{"role": "user", "content": problem["prompt"]}],
            }
            for problem in problems
        ]
        out = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if not rows:
            print(f"{name}: no problems, wrote an empty {out}")
            continue
        prompts = [row["conversations"][0]["content"] for row in rows]
        ids = [row["id"] for row in rows]
        lengths = [len(prompt) for prompt in prompts]
        print(f"{name}: {len(rows)} problems -> {out}")
        print(
            f"  prompt characters min/median/max "
            f"{min(lengths)}/{statistics.median(lengths)}/{max(lengths)}; "
            f"empty prompts {prompts.count('')}; "
            f"distinct prompts {len(set(prompts))}, distinct ids {len(set(ids))}"
        )
        print(f"  first: {ids[0]} {prompts[0][:72]!r}")
    for line in missing:
        print(line + ("; skipped" if args.benchmark == "all" else ""))
    return 1 if missing and args.benchmark != "all" else 0


if __name__ == "__main__":
    raise SystemExit(main())
