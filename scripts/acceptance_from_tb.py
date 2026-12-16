#!/usr/bin/env python3
"""Acceptance length from a mined-anchor run, read off its TensorBoard log.

Give it the config the run was started with::

    python scripts/acceptance_from_tb.py --config run.yaml [--ids]

A run with ``training.anchor_policy: mined`` and one sample per optimizer step
(``nproc_per_node``, ``batch_size``, ``accumulation_steps`` and ``log_interval``
all 1) logs two numbers per step. ``train/accept_len`` is the mean over that
sample's verify blocks of ``1 + accepted`` and ``train/mined_anchor_count`` is
how many such blocks it has: the chain of restart positions greedy serving
walks. So

    simple   = mean(accept_len)                      each problem weighs one
    weighted = sum(accept_len * count) / sum(count)  each block weighs one

are the two means ``check_acceptance.py`` and the service script report.

The config's data file is then read with its tokenizer, template and
``max_length``, and every problem's supervised tokens are counted the way the
trainer counts them, against ``sum(accept_len * count)``: the same number per
epoch when every chain walked its whole response. A gap means chains were
subsampled (``num_anchors`` too small), samples were dropped, or the run did
not cover the file. ``--ids`` also names the problem behind each step and
shows how many line up.
"""

from __future__ import annotations

import argparse
import glob
import inspect
import os
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ACCEPT = "train/accept_len"
COUNT = "train/mined_anchor_count"
FULL = "train/mined_full_accept"
# dflash_min_loss_tokens: every dflash-family strategy drops a sample with fewer
MIN_LOSS_TOKENS = 2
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


def config_path(path: str, config_dir: str) -> str:
    """A path from the config, taken from where the run was started or beside the config."""
    if not path or os.path.exists(path):
        return path
    beside = os.path.join(config_dir, path)
    return beside if os.path.exists(beside) else path


def shuffle_seed() -> int:
    """The seed the trainer shuffles the data with when nothing passes one."""
    from specforge.data.preprocessing import build_eagle3_dataset

    return inspect.signature(build_eagle3_dataset).parameters["shuffle_seed"].default


def trainer_rows(jsonl: str, max_prompts):
    """The data file's rows in the order the trainer takes them.

    The first ``max_prompts`` in file order when capped, then the dataset
    shuffled with the seed ``build_eagle3_dataset`` defaults to.
    """
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=jsonl, split="train")
    if max_prompts not in (None, 0) and max_prompts < len(dataset):
        dataset = dataset.select(range(max_prompts))
    return list(dataset.shuffle(seed=shuffle_seed()))


def supervised(jsonl: str, config, tokenizer) -> list:
    """``(id, supervised tokens, cut by max_length)`` per row, then the rows the trainer keeps."""
    from specforge.data.preprocessing import preprocess_conversations
    from specforge.data.template import TEMPLATE_REGISTRY

    data = config.data
    template = TEMPLATE_REGISTRY.get(data.chat_template)
    preformatted = data.is_preformatted
    out = []
    for row in trainer_rows(jsonl, data.max_prompts):
        parsed = preprocess_conversations(
            tokenizer,
            [row["text"] if preformatted else row["conversations"]],
            template,
            data.max_length,
            is_preformatted=preformatted,
            train_only_last_turn=data.train_only_last_turn,
            tools=[[]],
        )
        ids, mask = parsed["input_ids"][0], parsed["loss_mask"][0]
        out.append(
            (str(row.get("id", "")), int(mask.sum()), len(ids) >= data.max_length)
        )
    return out, [problem for problem in out if problem[1] >= MIN_LOSS_TOKENS]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--config", required=True, help="the run's config, as given to specforge train")
    add(
        "--run",
        default=None,
        help="where the events are (default: the config's output_dir)",
    )
    add("--jsonl", default=None, help="the data file (default: the config's own)")
    add("--ids", action="store_true", help="name the problem behind each step")
    add("--show", type=int, default=10, help="steps to list; 0 for none")
    add(
        "overrides",
        nargs="*",
        help="dotted overrides, if the run was started with them",
    )
    args = parser.parse_args(argv)

    from specforge.config import load_config

    config = load_config(args.config, args.overrides)
    training = config.training
    if training.anchor_policy != "mined":
        raise SystemExit(
            f"{args.config} has training.anchor_policy: {training.anchor_policy}; "
            "this reads a run with mined anchors"
        )
    config_dir = os.path.dirname(os.path.abspath(args.config))
    run = args.run or config_path(config.output_dir, config_dir)
    directory, scalars = read_scalars(run)
    absent = [tag for tag in (ACCEPT, COUNT) if tag not in scalars]
    if absent:
        raise SystemExit(f"{directory} logs no {absent}: the run was not a mined one")
    both = sorted(step for step in scalars[ACCEPT] if step in scalars[COUNT])
    stray = sorted(set(scalars[ACCEPT]) ^ set(scalars[COUNT]))
    live = [
        (step, scalars[ACCEPT][step], scalars[COUNT][step])
        for step in both
        if scalars[COUNT][step] > 0
    ]
    if not live:
        raise SystemExit(f"{directory} has no step with both numbers and an anchor")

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
    capped = [step for step, _, count in live if count >= training.num_anchors]
    print(
        f"chains at the num_anchors cap ({training.num_anchors}): {len(capped)}"
        + (f", first at step {capped[0]}" if capped else "")
    )
    crowded = [
        name
        for name in ("batch_size", "accumulation_steps", "log_interval")
        if getattr(training, name) != 1
    ]
    if config.deployment.trainer.nproc_per_node != 1:
        crowded.append("nproc_per_node")
    if crowded:
        print(
            f"warning: {', '.join(crowded)} are not 1, so a logged step can hold "
            "several problems: the simple mean and the token check are approximations"
        )

    path = args.jsonl or config.data.prompts_path or config.data.train_data_path
    where = config_path(path, config_dir)
    if not where or not os.path.exists(where):
        if args.jsonl:
            raise SystemExit(f"no data file at {where}")
        print(f"token check skipped: the config's data file {path} is not here")
        return 0

    from transformers import AutoTokenizer

    problems, kept = supervised(
        where,
        config,
        AutoTokenizer.from_pretrained(
            config.model.target_model_path,
            trust_remote_code=config.model.trust_remote_code,
        ),
    )
    epochs = training.num_epochs
    tokens = epochs * sum(problem[1] for problem in kept)
    ratio = committed / tokens if tokens else float("nan")
    print(
        f"token check: sum(accept_len * count) = {committed:.0f} against {tokens} "
        f"supervised tokens ({epochs} epoch{'s' if epochs != 1 else ''} of "
        f"{len(kept)} of {len(problems)} problems in {where}); ratio {ratio:.6f}; "
        f"cut by max_length {config.data.max_length}: "
        f"{sum(problem[2] for problem in kept)}"
    )
    holds = abs(ratio - 1.0) <= TOLERANCE
    if holds:
        print("  holds: every chain walked its whole response")
    else:
        print(
            "  off: below 1, chains were subsampled (raise training.num_anchors), "
            "samples were dropped or the run stopped early; above 1, the run "
            "covered the data more times than num_epochs says"
        )

    order = (
        [kept[index % len(kept)] for index in range(len(live))]
        if args.ids
        else [("", 0, False)] * len(live)
    )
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
            f"(seed {shuffle_seed()}); steps {len(live)}, problems {len(kept)}"
        )
    for step, ident, row, product in rows[: args.show]:
        print(
            f"  step {step:>6}  {ident[:44]:<44}  tokens {row:>6}  "
            f"anchors*accept {product:>9.1f}  diff {product - row:>7.1f}"
        )
    return 0 if holds else 1


if __name__ == "__main__":
    raise SystemExit(main())
