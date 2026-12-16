#!/usr/bin/env python3
"""Acceptance length from a mined-anchor training run's TensorBoard log.

A run with ``training.anchor_policy: mined`` and one sample per optimizer step
(``nproc_per_node``, ``batch_size``, ``accumulation_steps`` and ``log_interval``
all 1) logs two numbers per step. ``train/accept_len`` is the mean over that
sample's verify blocks of ``1 + accepted`` and ``train/mined_anchor_count`` is
how many such blocks it has: the chain of restart positions greedy serving
walks. So

    simple   = mean(accept_len)                      each problem weighs one
    weighted = sum(accept_len * count) / sum(count)  each block weighs one

are the two means ``check_acceptance.py`` and the service script report.

With ``--jsonl``, the file the run trained on, every problem's supervised
tokens are counted the way the trainer counts them and set against
``sum(accept_len * count)``: the same number when every chain walked its whole
response. A gap means chains were subsampled (``training.num_anchors`` too
small), samples were dropped, or the run did not cover the file exactly once.
``--ids`` also names the problem behind each step and shows how many line up.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ACCEPT = "train/accept_len"
COUNT = "train/mined_anchor_count"
FULL = "train/mined_full_accept"
TOLERANCE = 0.005


def read_scalars(where: str):
    """``{tag: {step: value}}`` from the event files under a run's output directory."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as error:
        raise SystemExit(
            f"reading the event files needs the tensorboard package: {error}"
        )
    directory = os.path.dirname(where) if os.path.isfile(where) else where
    for candidate in (directory, os.path.join(directory, "runs")):
        if glob.glob(os.path.join(candidate, "events.out.tfevents*")):
            directory = candidate
            break
    else:
        raise SystemExit(f"no event files under {where}")
    store = EventAccumulator(directory, size_guidance={"scalars": 0}).Reload()
    return directory, {
        tag: {event.step: event.value for event in store.Scalars(tag)}
        for tag in store.Tags().get("scalars", [])
    }


def read_rows(jsonl: str, shuffled: bool, seed: int) -> list:
    """The JSONL's rows, in file order or in the order the trainer takes them."""
    if not shuffled:
        with open(jsonl, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    from datasets import load_dataset

    return list(
        load_dataset("json", data_files=jsonl, split="train").shuffle(seed=seed)
    )


def supervised(jsonl: str, args, tokenizer) -> list:
    """``(id, supervised tokens, cut by max_length, kept by the trainer)`` per problem."""
    from specforge.data.loss_mask import has_consecutive_supervised_tokens
    from specforge.data.preprocessing import preprocess_conversations
    from specforge.data.template import TEMPLATE_REGISTRY

    template = TEMPLATE_REGISTRY.get(args.chat_template)
    out = []
    for row in read_rows(jsonl, args.ids, args.seed):
        parsed = preprocess_conversations(
            tokenizer,
            [row["conversations"]],
            template,
            args.max_length,
            train_only_last_turn=args.train_only_last_turn,
            tools=[[]],
        )
        ids, mask = parsed["input_ids"][0], parsed["loss_mask"][0]
        tokens = int(mask.sum())
        out.append(
            (
                str(row.get("id", "")),
                tokens,
                len(ids) >= args.max_length,
                tokens >= args.min_loss_tokens
                and has_consecutive_supervised_tokens(mask),
            )
        )
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--run", required=True, help="the run's output_dir (or its runs/ directory)")
    add(
        "--num-anchors",
        type=int,
        default=None,
        help="the run's training.num_anchors, to spot chains that were subsampled",
    )
    add(
        "--jsonl",
        default=None,
        help="the file the run trained on: turns on the token check",
    )
    add(
        "--target-path",
        default=None,
        help="the target model's path, for the tokenizer the check needs",
    )
    add("--chat-template", default="qwen3.5")
    add("--max-length", type=int, default=2048, help="the run's data.max_length")
    add("--min-loss-tokens", type=int, default=2)
    add("--train-only-last-turn", action="store_true")
    add(
        "--ids",
        action="store_true",
        help="name the problem behind each step; needs the run's shuffle seed",
    )
    add("--seed", type=int, default=42, help="the trainer shuffles the data with it")
    add("--show", type=int, default=10, help="steps to list; 0 for none")
    args = parser.parse_args(argv)
    if args.jsonl and not args.target_path:
        parser.error("--jsonl needs --target-path for its tokenizer")

    directory, scalars = read_scalars(args.run)
    absent = [tag for tag in (ACCEPT, COUNT) if tag not in scalars]
    if absent:
        raise SystemExit(
            f"{directory} logs no {absent}: was the run launched with "
            "training.anchor_policy: mined?"
        )
    both = sorted(step for step in scalars[ACCEPT] if step in scalars[COUNT])
    stray = sorted(set(scalars[ACCEPT]) ^ set(scalars[COUNT]))
    live = [
        (step, scalars[ACCEPT][step], scalars[COUNT][step])
        for step in both
        if scalars[COUNT][step] > 0
    ]
    if not live:
        raise SystemExit(f"{directory} has no step with both tags and an anchor")

    accepts = [accept for _, accept, _ in live]
    counts = [count for _, _, count in live]
    anchors = sum(counts)
    committed = sum(accept * count for _, accept, count in live)
    spread = (
        statistics.stdev(accepts) / len(accepts) ** 0.5 if len(accepts) > 1 else 0.0
    )
    print(f"events: {directory}")
    print(
        f"steps: {len(both)} with both numbers, {len(stray)} with one, "
        f"{len(both) - len(live)} without anchors"
    )
    print(
        f"anchors: {anchors:.0f} in all; per step min/median/max "
        f"{min(counts)}/{statistics.median(counts)}/{max(counts)}"
    )
    print(
        f"acceptance length: simple {statistics.fmean(accepts):.4f} "
        f"(+- {spread:.4f}), weighted {committed / anchors:.4f}; "
        f"per step min/max {min(accepts):.4f}/{max(accepts):.4f}"
    )
    if FULL in scalars:
        full = sum(scalars[FULL].get(step, 0.0) * count for step, _, count in live)
        print(f"blocks accepted in full: {100.0 * full / anchors:.1f}%")
    if args.num_anchors is not None:
        capped = [step for step, _, count in live if count >= args.num_anchors]
        print(
            f"chains at the num_anchors cap ({args.num_anchors}): {len(capped)}"
            + (f", first at step {capped[0]}" if capped else "")
        )
    if not args.jsonl:
        return 0

    from transformers import AutoTokenizer

    problems = supervised(
        args.jsonl,
        args,
        AutoTokenizer.from_pretrained(args.target_path, trust_remote_code=True),
    )
    kept = [problem for problem in problems if problem[3]]
    tokens = sum(problem[1] for problem in kept)
    ratio = committed / tokens if tokens else float("nan")
    print(
        f"token check: sum(accept_len * count) = {committed:.0f} against "
        f"{tokens} supervised tokens in {len(kept)} of {len(problems)} problems of "
        f"{args.jsonl}; ratio {ratio:.6f}; cut by max_length {args.max_length}: "
        f"{sum(problem[2] for problem in kept)}"
    )
    holds = abs(ratio - 1.0) <= TOLERANCE
    if holds:
        print("  holds: every chain walked its whole response")
    else:
        print(
            "  off: below 1, chains were subsampled (raise training.num_anchors), "
            "samples were dropped or the run stopped early; above 1, the run "
            "covered the file more than once"
        )

    order = kept if args.ids else [("", 0, False, True)] * len(live)
    rows = [
        (step, problem[0], problem[1], accept * count)
        for (step, accept, count), problem in zip(live, order)
    ]
    if args.ids:
        lined = sum(
            abs(product - row) <= 0.01 + 0.001 * row for _, _, row, product in rows
        )
        print(
            f"order: {lined}/{len(rows)} steps line up with a problem "
            f"(seed {args.seed}); steps {len(live)}, problems {len(kept)}"
        )
    for step, ident, row, product in rows[: args.show]:
        print(
            f"  step {step:>6}  {ident[:44]:<44}  tokens {row:>6}  "
            f"anchors*accept {product:>9.1f}  diff {product - row:>7.1f}"
        )
    return 0 if holds else 1


if __name__ == "__main__":
    raise SystemExit(main())
