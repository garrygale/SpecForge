#!/usr/bin/env python3
"""Acceptance-length evaluation for DFlash/Domino draft models.

Standalone and in-process (``scripts/check_acceptance.py``): the draft
proposes through the training wrapper and the target verifies with exact
rollback, so at T=0 the committed tokens equal plain greedy decoding. The
target may span several NPUs (``--target-devices``), a tkv draft reads the
target's real cache, and any failure exits non-zero. It covers HumanEval,
GSM8K, MATH-500 and MBPP, multi-NPU problem sharding, and optional NPU
W8A8/W4A4/mixed quantization of the draft. The loop is
``inference/acceptance.py``.

Prompts are single user turns rendered by the target tokenizer's built-in
chat template with thinking on by default (matching the training ``qwen3.5``
template); use ``--no-enable-thinking`` or ``--no-use-chat-template`` only for
diagnostics or to match a non-thinking training recipe.

Two torch paths of the target, HF's loop over the MoE experts and its chunked
delta rule on short chunks, are swapped for batched forms at start-up, each
kept only where it matches the stock layer on the device; ``--no-fast-path``
keeps the stock ones. The run prints how long each phase took.

``--server-url`` verifies against the SGLang spec-capture server the online
runs use: each step sends the committed prefix and its chunk, and reads back
the hidden state before lm_head and the taps. Nothing of the target is loaded
but its embedding, its lm_head and, for a tkv draft, the K/V projections.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Optional

import torch

from inference.acceptance import (
    Options,
    aggregate_stats,
    apply_quantize,
    build_mbpp_prompt,
    load_gsm8k,
    load_humaneval,
    load_math500,
    load_mbpp,
    load_problems,
    run_check,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join("outputs", "acceptance")
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_apply_quantize = apply_quantize


def _npu_available() -> bool:
    npu = getattr(torch, "npu", None)
    return bool(npu is not None and npu.is_available())


def _resolve_device(npu_id: Optional[int] = None) -> str:
    if npu_id is not None:
        torch.npu.set_device(npu_id)
        return f"npu:{npu_id}"
    if _npu_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _shard(problems, npu_id, num_npus):
    if npu_id is None or not num_npus:
        return problems
    return [p for index, p in enumerate(problems) if index % num_npus == npu_id]


def run_acceptance_check(
    draft_path: str,
    target_path: str,
    humaneval_path: str,
    *,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    use_chat_template: bool = True,
    enable_thinking: bool = True,
    universal_prefix: str = "",
    include_incomplete_blocks: bool = False,
    npu_id: Optional[int] = None,
    num_npus: Optional[int] = None,
    timestamp: Optional[str] = None,
    quantize: Optional[str] = None,
    benchmark: str = "humaneval",
    gsm8k_path: Optional[str] = None,
    math500_path: Optional[str] = None,
    mbpp_path: Optional[str] = None,
    max_problems: Optional[int] = None,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    target_devices: Optional[str] = None,
    tkv_source: str = "cache",
    attention: str = "sdpa",
    dtype: Optional[str] = None,
    check_lossless: int = 4,
    out_dir: str = _OUT_DIR,
    trust_remote_code: bool = True,
    fast_path: bool = True,
    server_url: Optional[str] = None,
    server_timeout: float = 300.0,
) -> dict[str, Any]:
    """One shard of one benchmark: the call the command line makes."""
    device = _resolve_device(npu_id)
    devices = (
        [part.strip() for part in target_devices.split(",")]
        if target_devices
        else [device]
    )
    on_cpu = all(torch.device(item).type == "cpu" for item in devices)
    if dtype is None:
        weight_dtype = torch.float32 if on_cpu else torch.bfloat16
    else:
        weight_dtype = _DTYPES[dtype]
    problems = load_problems(
        benchmark,
        humaneval_path,
        gsm8k_path=gsm8k_path,
        math500_path=math500_path,
        mbpp_path=mbpp_path,
        universal_prefix=universal_prefix,
    )
    if max_problems is not None:
        problems = problems[:max_problems]
    return run_check(
        draft_path,
        target_path,
        _shard(problems, npu_id, num_npus),
        devices=devices,
        dtype=weight_dtype,
        out_dir=out_dir,
        timestamp=timestamp,
        npu_suffix=f"_npu{npu_id}" if npu_id is not None else "",
        options=Options(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        ),
        tkv_source=tkv_source,
        attention=attention,
        quantize=quantize,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
        include_incomplete=include_incomplete_blocks,
        check_lossless=check_lossless,
        trust_remote_code=trust_remote_code,
        fast_path=fast_path,
        server_url=server_url,
        server_timeout=server_timeout,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--draft-path", required=True)
    add("--target-path", required=True)
    add(
        "--humaneval-path",
        default=os.path.join(_SCRIPT_DIR, "human-eval-v2-20210705.jsonl"),
    )
    add(
        "--gsm8k-path",
        default=os.path.join(_SCRIPT_DIR, "gsm8k_test.jsonl"),
    )
    add(
        "--math500-path",
        default=os.path.join(_SCRIPT_DIR, "math500-test.jsonl"),
    )
    add(
        "--mbpp-path",
        default=os.path.join(_SCRIPT_DIR, "sanitized-mbpp.json"),
    )
    add(
        "--benchmark",
        default="humaneval",
        choices=["humaneval", "gsm8k", "math500", "mbpp"],
    )
    add("--max-problems", type=int, default=None, help="stop after this many problems")
    add("--max-new-tokens", type=int, default=1024)
    add("--temperature", type=float, default=0.0)
    add("--top-k", type=int, default=0, help="target top-k at T>0; 0 leaves it off")
    add("--top-p", type=float, default=1.0, help="target top-p at T>0")
    add("--seed", type=int, default=None)
    add(
        "--use-chat-template",
        action="store_true",
        default=True,
        help="wrap each prompt in the target tokenizer's built-in chat "
        "template (default)",
    )
    add(
        "--no-use-chat-template",
        action="store_false",
        dest="use_chat_template",
    )
    add(
        "--enable-thinking",
        action="store_true",
        default=True,
        help="render the chat template with thinking on (default; matches the "
        "training qwen3.5 template)",
    )
    add(
        "--no-enable-thinking",
        action="store_false",
        dest="enable_thinking",
        help="render the chat template with thinking off",
    )
    add("--universal-prefix", default="")
    add("--include-incomplete-blocks", action="store_true")
    add(
        "--npu-id",
        type=int,
        default=None,
        help="this shard's NPU, once the problems are split over NPUs",
    )
    add(
        "--num-npus",
        type=int,
        default=None,
        help="split the problems over this many NPUs, one process each",
    )
    add(
        "--target-devices",
        default=None,
        help="comma-separated devices the target is spread over, e.g. npu:0,npu:1",
    )
    add(
        "--tkv-source",
        default="cache",
        choices=["cache", "taps"],
        help="where a tkv draft reads the context K/V: the target's real cache "
        "(serving) or the taps it was trained on",
    )
    add("--attention", default="sdpa", choices=["sdpa", "eager"])
    add(
        "--server-url",
        default=None,
        help="verify against SGLang's spec-capture server here instead of a "
        "local copy of the target: it must run with --enable-spec-capture "
        "and the draft's taps as --spec-capture-aux-layer-ids, and the shell "
        "needs the Mooncake variables of a training run",
    )
    add(
        "--server-timeout",
        type=float,
        default=300.0,
        help="seconds to wait for one capture request",
    )
    add(
        "--no-fast-path",
        dest="fast_path",
        action="store_false",
        help="keep the target's stock MoE loop and chunked delta rule",
    )
    add(
        "--dtype",
        default=None,
        choices=sorted(_DTYPES),
        help="default bfloat16 off CPU, float32 on it",
    )
    add(
        "--check-lossless",
        type=int,
        default=4,
        help="compare the first 16 generated tokens of this many problems with "
        "plain greedy; 0 disables",
    )
    add("--out-dir", default=_OUT_DIR)
    add("--timestamp", default=None)
    add(
        "--quantize",
        choices=["w8a8", "w4a4", "mixed"],
        default=None,
        help="NPU quantization of the draft",
    )
    add("--trust-remote-code", action="store_true", default=True)
    add(
        "--no-trust-remote-code",
        action="store_false",
        dest="trust_remote_code",
    )
    return parser


def _launch(argv, num_npus, timestamp) -> int:
    env = dict(os.environ)
    root = os.path.dirname(_SCRIPT_DIR)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{pythonpath}" if pythonpath else root
    children = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                *argv,
                "--npu-id",
                str(index),
                "--num-npus",
                str(num_npus),
                "--timestamp",
                timestamp,
            ],
            env=env,
        )
        for index in range(num_npus)
    ]
    codes = [child.wait() for child in children]
    return 0 if not any(codes) else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = _parser()
    args = parser.parse_args(argv)
    if args.num_npus and args.num_npus > 1 and args.npu_id is None:
        if args.target_devices:
            parser.error(
                "--target-devices spreads one target over several devices; it "
                "cannot be combined with --num-npus, which runs one target per NPU"
            )
        return _launch(
            argv,
            args.num_npus,
            args.timestamp or datetime.now().strftime("%y%m%d%H%M%S"),
        )
    summary = run_acceptance_check(**vars(args))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
