#!/usr/bin/env python3
# coding=utf-8
"""Re-generate assistant responses for a Nemotron JSONL subset using a local vLLM service.

Sends each sample's user prompt(s) to a vLLM server (OpenAI-compatible API) and
replaces the original assistant responses with the model's output.  All metadata
fields (``idx``, ``id``, ``source``, ``source_id``) are preserved.

Multi-turn conversations are handled sequentially: each user -> assistant pair is
regenerated in turn, with the regenerated assistant response fed into the context
for the next turn.

When the model returns ``reasoning_content`` (e.g. with ``--enable-reasoning``
and a vLLM reasoning parser), it is stored on the regenerated assistant message
so the thinking content is preserved for training.

Use ``--feed-reasoning`` to also feed the regenerated ``reasoning_content`` back
into the request history for subsequent turns (off by default).

The vLLM server must be started with a reasoning parser (e.g.
``--reasoning-parser qwen3``) for the API to return thinking text in
``message.reasoning``. Without it, vLLM leaves ``reasoning`` empty and keeps
all tokens in ``content``, so no ``reasoning_content`` can be saved. The
script reads ``reasoning`` first and falls back to ``reasoning_content`` for
older vLLM releases.

Responses cut off by ``max_tokens`` (``finish_reason == "length"``) are kept,
not discarded: the assistant message gets a ``"truncated": true`` flag, and if
the cap was hit while the model was still thinking (no answer text emitted),
the partial reasoning becomes the message content so the sample still counts
as a success.

Use ``--retry-over-tokens N`` to raise the cap later without redoing
everything: feed the previous run's output back as ``--input`` and a sample
is regenerated only when the responses already in the file look at risk --
any assistant turn whose tokens (``reasoning_content`` + ``content``)
exceed N, a ``"truncated"`` flag, or a user turn without a response behind
it (freshly converted inputs qualify here). Everything else is written to
the new output unchanged, responses and all. Counts come from the server's
``POST /tokenize`` endpoint, so the served model's own tokenizer is used.
vLLM's ``max_tokens`` caps generated tokens only -- prompt and
chat-template tokens are charged to the context window instead -- so N
compares against the completion budget alone, minus slack for the handful
of <think>/</think>/EOS tokens the text count misses (e.g. 8000 for a
previous 8192 cap). Default -1 regenerates every sample.

``--resume`` continues an interrupted run: samples whose ``id`` is already
in the output or error file are skipped and new results are appended.
Results are written in completion order, so the skip goes by ``id``, not by
line count; every sample needs a unique, non-empty string ``id``.  A torn
last line left by a killed run is dropped.  Anything else that does not
parse, a missing ``id`` or duplicate ids abort the resume rather than
silently losing samples.

Usage::

    python scripts/regen_responses.py
    python scripts/regen_responses.py --input ./subsets/CodeInstruct.jsonl --temperature 0.9 --top-k 50 --top-p 0.95 --enable-reasoning --reasoning-effort high --max-reasoning-tokens 2048 --num-workers 64
    python scripts/regen_responses.py --enable-reasoning --feed-reasoning
    python scripts/regen_responses.py --input ./regenerated/CodeInstruct_regen.jsonl --max-tokens 16384 --retry-over-tokens 8000

Edit the defaults in the ``Configuration`` block at the top of this file,
or override them via CLI arguments.
"""

# ---- Configuration ---------------------------------------------------------
# Override any of these via CLI arguments (see --help).

DATASET_PATH = "./nemotron_subsets/CodeInstruct.jsonl"
VLLM_BASE_URL = "http://localhost:8000/v1"
MODEL_NAME = "default"          # model name as registered in vLLM
TEMPERATURE = 0.7
TOP_K = 0                       # top-k sampling; 0 disables it (vLLM default)
TOP_P = 1.0                     # top-p / nucleus sampling; 1.0 disables it
ENABLE_REASONING = False        # toggle thinking-model controls on/off
REASONING_EFFORT = "medium"     # none|minimal|low|medium|high|xhigh|max
MAX_REASONING_TOKENS = None     # None = no cap; int = thinking_token_budget
FEED_REASONING = False          # include regenerated reasoning_content in later-turn requests
MAX_TOKENS = 4096
NUM_WORKERS = 32
REQUEST_TIMEOUT = 600.0         # per-request timeout in seconds; raise for long generations
OUTPUT_DIR = "./regenerated"
RETRY_OVER_TOKENS = -1          # >0: only regenerate samples whose saved response exceeds this many tokens
# ----------------------------------------------------------------------------

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Any, Dict, List, Optional, Set

import httpx
from openai import OpenAI
from tqdm import tqdm


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-generate Nemotron dataset responses using a local vLLM service"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=DATASET_PATH,
        help=f"Path to input JSONL subset (default: {DATASET_PATH})",
    )
    parser.add_argument(
        "--vllm-url",
        type=str,
        default=VLLM_BASE_URL,
        help=f"vLLM OpenAI-compatible base URL (default: {VLLM_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE,
        help=f"Sampling temperature (default: {TEMPERATURE})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help=f"Top-k sampling; 0 disables it (default: {TOP_K})",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P,
        help=f"Top-p (nucleus) sampling, 0.0-1.0 (default: {TOP_P})",
    )
    parser.add_argument(
        "--enable-reasoning",
        dest="enable_reasoning",
        action=argparse.BooleanOptionalAction,
        default=ENABLE_REASONING,
        help=(
            "Send reasoning controls (reasoning_effort and thinking_token_budget) "
            "with each request. Use --no-enable-reasoning for instruct models "
            f"(default: {ENABLE_REASONING})"
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        default=REASONING_EFFORT,
        help=(
            "Reasoning effort level, sent only when --enable-reasoning is set "
            f"(default: {REASONING_EFFORT})"
        ),
    )
    parser.add_argument(
        "--max-reasoning-tokens",
        type=int,
        default=MAX_REASONING_TOKENS,
        help=(
            "Max reasoning tokens (thinking_token_budget); None sends no limit. "
            "Only sent when --enable-reasoning is set. Requires the vLLM server "
            "to be started with --reasoning-parser / --reasoning-config "
            f"(default: {MAX_REASONING_TOKENS})"
        ),
    )
    parser.add_argument(
        "--feed-reasoning",
        dest="feed_reasoning",
        action=argparse.BooleanOptionalAction,
        default=FEED_REASONING,
        help=(
            "Include regenerated reasoning_content in the request history for "
            "subsequent turns of multi-turn conversations. Use "
            "--no-feed-reasoning to keep sending only role/content "
            f"(default: {FEED_REASONING})"
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help=f"Max generation tokens (default: {MAX_TOKENS})",
    )
    parser.add_argument(
        "--retry-over-tokens",
        type=int,
        default=RETRY_OVER_TOKENS,
        help=(
            "Only regenerate samples whose existing responses are at risk "
            "of truncation: any assistant turn (reasoning_content + content) "
            "over this many tokens, a truncated flag, or a user turn "
            "without a response. Other samples are written to the output "
            "unchanged, keeping the responses already in the input file. "
            "vLLM max_tokens caps generated tokens only (the chat template "
            "does not count), so leave slack for special tokens "
            f"(default: {RETRY_OVER_TOKENS} = regenerate all)"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help=f"Concurrent worker threads (default: {NUM_WORKERS})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=REQUEST_TIMEOUT,
        help=(
            "Per-request timeout in seconds for chat completion calls. "
            "The OpenAI SDK default is 600s, too short for very long "
            f"generations (default: {REQUEST_TIMEOUT})"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip samples whose id is already in the output or error file",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Regenerate only the first N samples (for testing)",
    )
    args = parser.parse_args()
    if args.resume and args.retry_over_tokens >= 0:
        parser.error("--resume cannot be combined with --retry-over-tokens")
    return args


# ---------------------------------------------------------------------------
#  Regeneration logic (runs in worker threads -- do NOT write to files here)
# ---------------------------------------------------------------------------

def regenerate_one(
    client: OpenAI,
    sample: Dict[str, Any],
    model: str,
    temperature: float,
    max_tokens: int,
    top_k: int,
    top_p: float,
    enable_reasoning: bool,
    reasoning_effort: str,
    max_reasoning_tokens: Optional[int],
    feed_reasoning: bool,
) -> Dict[str, Any]:
    """Regenerate all assistant responses in a single sample.

    Returns the updated sample dict with a ``status`` key set to ``"success"``
    or ``"error"``.  On error, an ``error`` key with the message is added.
    On success, each regenerated assistant message carries the model's
    ``reasoning_content`` when the API returns it.
    """
    messages = sample.get("conversations")
    if not isinstance(messages, list) or len(messages) == 0:
        sample["status"] = "error"
        sample["error"] = "Sample has no 'conversations' list or list is empty"
        return sample

    if messages[0].get("role") == "assistant":
        sample["status"] = "error"
        sample["error"] = "Conversation starts with an assistant message"
        return sample

    regenerated: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            regenerated.append(msg)

        elif role == "user":
            regenerated.append(msg)
            # Build conversation-so-far and send to vLLM
            chat_messages = _to_openai_messages(
                regenerated, include_reasoning=feed_reasoning
            )
            try:
                extra_body = {"top_k": top_k}
                if enable_reasoning:
                    extra_body["reasoning_effort"] = reasoning_effort
                    if max_reasoning_tokens is not None:
                        extra_body["thinking_token_budget"] = max_reasoning_tokens

                resp = client.chat.completions.create(
                    model=model,
                    messages=chat_messages,
                    temperature=temperature,
                    top_p=top_p,
                    extra_body=extra_body,
                    max_tokens=max_tokens,
                    stream=False,
                )
            except Exception as exc:
                sample["status"] = "error"
                sample["error"] = f"vLLM request failed: {exc}"
                return sample

            choice = resp.choices[0]
            new_content = choice.message.content
            reasoning_content = _extract_reasoning_content(choice.message)
            truncated = choice.finish_reason == "length"
            if new_content is None:
                if truncated and reasoning_content:
                    # Cap hit while still thinking: keep the partial reasoning
                    # as the answer instead of dropping the sample.
                    new_content = reasoning_content
                    reasoning_content = None
                else:
                    sample["status"] = "error"
                    sample["error"] = "vLLM returned empty content"
                    return sample

            resp_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": new_content,
            }
            if reasoning_content is not None:
                resp_msg["reasoning_content"] = reasoning_content
            if truncated:
                resp_msg["truncated"] = True
            regenerated.append(resp_msg)

        elif role == "assistant":
            # Skip original assistant messages -- they are replaced by the
            # regenerated ones appended after each user turn above.
            continue

        else:
            sample["status"] = "error"
            sample["error"] = f"Unknown message role: {role!r}"
            return sample

    sample["conversations"] = regenerated
    sample["status"] = "success"
    return sample


def _extract_reasoning_content(message: Any) -> Optional[str]:
    """Return the assistant message's reasoning text from a vLLM response.

    vLLM >= 0.26 exposes it as ``message.reasoning``; older releases used
    ``message.reasoning_content``. Some OpenAI SDK versions only surface
    non-standard fields via ``model_extra``, so fall back to the raw dump.
    """
    for key in ("reasoning", "reasoning_content"):
        value = getattr(message, key, None)
        if value is not None:
            return value
    extras = getattr(message, "model_extra", None) or {}
    for key in ("reasoning", "reasoning_content"):
        value = extras.get(key)
        if value is not None:
            return value
    try:
        dumped = message.model_dump()
    except Exception:
        dumped = {}
    for key in ("reasoning", "reasoning_content"):
        value = dumped.get(key)
        if value is not None:
            return value
    return None


def _to_openai_messages(
    conversations: List[Dict[str, Any]],
    include_reasoning: bool = False,
) -> List[Dict[str, str]]:
    """Convert internal conversation format to OpenAI chat messages.

    By default only keeps ``role`` and ``content`` keys -- extra fields like
    ``reasoning_content`` that some Nemotron samples may carry are stripped.
    With ``include_reasoning=True``, a non-None ``reasoning_content`` on an
    assistant message is preserved so the model sees its own previous thinking.
    """
    openai_messages = []
    for msg in conversations:
        if msg.get("role") not in ("system", "user", "assistant"):
            continue
        openai_msg: Dict[str, str] = {
            "role": msg["role"],
            "content": msg["content"],
        }
        if include_reasoning:
            reasoning_content = msg.get("reasoning_content")
            if reasoning_content is not None:
                openai_msg["reasoning_content"] = reasoning_content
        openai_messages.append(openai_msg)
    return openai_messages


def _has_complete_responses(conversations: List[Dict[str, Any]]) -> bool:
    """True when every user turn has an assistant response with text."""
    n_user = 0
    n_resp = 0
    for msg in conversations:
        role = msg.get("role")
        if role == "user":
            n_user += 1
        elif role == "assistant" and (
            msg.get("content") or msg.get("reasoning_content")
        ):
            n_resp += 1
    return n_user > 0 and n_resp >= n_user


def _server_root(vllm_url: str) -> str:
    root = vllm_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


def _tokenize_count(server_root: str, model: str, text: str) -> Optional[int]:
    """Token count of *text* from the server's /tokenize endpoint, or None."""
    try:
        resp = httpx.post(
            f"{server_root}/tokenize",
            json={"model": model, "prompt": text, "add_special_tokens": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return int(resp.json()["count"])
    except Exception:
        return None


def _count_sample_tokens(
    server_root: str, model: str, sample: Dict[str, Any]
) -> Optional[int]:
    """Max per-turn token count of a sample's existing responses; None on
    failure.

    Each assistant turn got its own max_tokens budget, so only the longest
    turn decides whether the sample could have been cut short.
    """
    max_turn = 0
    for msg in sample.get("conversations", []):
        if msg.get("role") != "assistant":
            continue
        turn = 0
        for key in ("reasoning_content", "content"):
            text = msg.get(key)
            if text:
                count = _tokenize_count(server_root, model, text)
                if count is None:
                    return None
                turn += count
        max_turn = max(max_turn, turn)
    return max_turn


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    os.makedirs(args.output_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(args.input))[0]
    output_path = os.path.join(args.output_dir, f"{stem}_regen.jsonl")
    error_path = os.path.join(args.output_dir, f"{stem}_regen_error.jsonl")

    # --- Load all samples into memory (JSONL lines are small, this is fine) ---
    print(f"Loading samples from {args.input} ...")
    samples: List[Dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    total = len(samples)
    print(f"  {total} samples loaded")

    if args.num_samples is not None and args.num_samples < total:
        samples = samples[: args.num_samples]
        total = len(samples)
        print(f"  Limited to first {total} samples (--num-samples)")

    # --- Resume: skip samples already in the output / error files ---
    if args.resume:
        done = _done_ids(output_path) | _done_ids(error_path)
        ids = [sample.get("id") for sample in samples]
        if any(not isinstance(i, str) or not i.strip() for i in ids):
            raise ValueError("--resume needs a non-empty string 'id' on every sample")
        if len(set(ids)) != len(ids):
            counts = Counter(ids)
            dup = [i for i, c in counts.items() if c > 1]
            raise ValueError(
                f"--resume needs unique ids; duplicated ids (first of "
                f"{len(dup)}): {dup[0]!r} appears {counts[dup[0]]} times"
            )
        stale = len(done.difference(ids))
        if stale:
            print(
                f"  WARNING: {stale} ids in the output/error files are not "
                "in this input"
            )
        samples = [s for s, i in zip(samples, ids) if i not in done]
        print(f"Resume: skipping {len(done) - stale} already-processed samples")
        total = len(samples)
        if total == 0:
            print("All samples already processed. Nothing to do.")
            return

    # --- Test connectivity ---
    print(f"Testing connection to vLLM at {args.vllm_url} ...")
    # One thread-safe client for the whole run. A client per sample left a
    # pooled connection open per sample that only the cyclic GC ever released,
    # which ran long runs out of file descriptors.
    client = OpenAI(base_url=args.vllm_url, api_key="not-needed", timeout=args.timeout)
    try:
        test_extra_body = {"top_k": args.top_k}
        if args.enable_reasoning:
            test_extra_body["reasoning_effort"] = args.reasoning_effort
            if args.max_reasoning_tokens is not None:
                test_extra_body["thinking_token_budget"] = args.max_reasoning_tokens

        test_resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1,
            temperature=0.0,
            top_p=args.top_p,
            extra_body=test_extra_body,
        )
        if test_resp.choices[0].message.content is not None:
            print("  Connection OK")
        else:
            print("  WARNING: test request returned empty content -- continuing anyway")
    except Exception as e:
        raise ConnectionError(
            f"Failed to connect to vLLM at {args.vllm_url}: {e}"
        ) from e

    # --- Retry selection: keep samples whose existing responses are safely short ---
    kept_records: List[Dict[str, Any]] = []
    if args.retry_over_tokens >= 0:
        server_root = _server_root(args.vllm_url)
        if _tokenize_count(server_root, args.model, "hello") is None:
            raise ConnectionError(f"/tokenize endpoint not usable at {server_root}")

        selected: List[Dict[str, Any]] = []
        pending: List[Dict[str, Any]] = []
        n_missing = n_trunc = 0
        for sample in samples:
            conversations = sample.get("conversations", [])
            if not _has_complete_responses(conversations):
                n_missing += 1
                selected.append(sample)
            elif any(
                msg.get("truncated")
                for msg in conversations
                if msg.get("role") == "assistant"
            ):
                n_trunc += 1
                selected.append(sample)
            else:
                pending.append(sample)

        n_over = n_count_fail = 0
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {}
            for sample in pending:
                fut = executor.submit(
                    _count_sample_tokens, server_root, args.model, sample
                )
                futures[fut] = sample
            for f in tqdm(
                as_completed(futures), total=len(futures), desc="Counting tokens"
            ):
                sample = futures[f]
                max_turn = f.result()
                if max_turn is None:
                    n_count_fail += 1
                    selected.append(sample)
                elif max_turn > args.retry_over_tokens:
                    n_over += 1
                    selected.append(sample)
                else:
                    kept = dict(sample)
                    kept["status"] = "success"
                    kept_records.append(kept)

        samples = selected
        total = len(samples)
        print(
            f"Retry > {args.retry_over_tokens} tokens: regenerating {total} "
            f"(over threshold: {n_over}, truncated flag: {n_trunc}, "
            f"incomplete responses: {n_missing}, counting failed: {n_count_fail}); "
            f"keeping {len(kept_records)}"
        )

    # --- Print configuration ---
    print("-" * 50)
    print(f"Configuration:")
    print(f"  Input:        {args.input}")
    print(f"  vLLM URL:     {args.vllm_url}")
    print(f"  Model:        {args.model}")
    print(f"  Temperature:  {args.temperature}")
    print(f"  Top-k:        {args.top_k}")
    print(f"  Top-p:        {args.top_p}")
    print(f"  Reasoning:    {'on' if args.enable_reasoning else 'off'}")
    print(f"  Effort:       {args.reasoning_effort}")
    print(f"  Think cap:    {args.max_reasoning_tokens}")
    print(f"  Feed back:    {'on' if args.feed_reasoning else 'off'}")
    print(f"  Max tokens:   {args.max_tokens}")
    print(f"  Timeout:      {args.timeout:g}s")
    print(f"  Workers:      {args.num_workers}")
    print(f"  Output:       {output_path}")
    print(f"  Errors:       {error_path}")
    print(f"  Resume:       {args.resume}")
    print(f"  Samples:      {total}")
    print("-" * 50)

    # --- Regenerate ---
    write_lock = Lock()
    success_count = len(kept_records)
    error_count = 0
    reasoning_saved = 0
    truncated_count = 0

    start_time = time.time()

    with (
        client,  # closed when the run ends
        open(output_path, "a" if args.resume else "w", encoding="utf-8") as output_fh,
        open(error_path, "a" if args.resume else "w", encoding="utf-8") as error_fh,
        ThreadPoolExecutor(max_workers=args.num_workers) as executor,
    ):
        # Kept samples (responses already in the input) are written first so
        # the output is complete even if the run dies mid-way through
        # regeneration.
        for rec in kept_records:
            output_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if any(
                msg.get("role") == "assistant"
                and msg.get("reasoning_content") is not None
                for msg in rec.get("conversations", [])
            ):
                reasoning_saved += 1
        if kept_records:
            output_fh.flush()

        futures = {
            executor.submit(
                regenerate_one,
                client,
                sample,
                args.model,
                args.temperature,
                args.max_tokens,
                args.top_k,
                args.top_p,
                args.enable_reasoning,
                args.reasoning_effort,
                args.max_reasoning_tokens,
                args.feed_reasoning,
            ): i
            for i, sample in enumerate(samples)
        }

        for f in tqdm(as_completed(futures), total=len(futures), desc="Regenerating"):
            result = f.result()
            with write_lock:
                if result.get("status") == "success":
                    output_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output_fh.flush()
                    if any(
                        msg.get("role") == "assistant"
                        and msg.get("reasoning_content") is not None
                        for msg in result.get("conversations", [])
                    ):
                        reasoning_saved += 1
                    if any(
                        msg.get("truncated")
                        for msg in result.get("conversations", [])
                    ):
                        truncated_count += 1
                    success_count += 1
                else:
                    error_fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                    error_fh.flush()
                    error_count += 1

    elapsed = time.time() - start_time
    print("-" * 50)
    print(f"Done in {elapsed:.1f}s")
    if kept_records:
        print(
            f"  Success: {success_count} "
            f"(regenerated {success_count - len(kept_records)}, "
            f"kept {len(kept_records)})"
        )
    else:
        print(f"  Success: {success_count}")
    print(f"  Errors:  {error_count}")
    print(f"  Truncated (kept): {truncated_count}")
    if args.enable_reasoning:
        print(f"  With reasoning: {reasoning_saved}")
    print(f"  Output:  {output_path}")
    if error_count > 0:
        print(f"  Errors:  {error_path}")
    if args.enable_reasoning and success_count > 0 and reasoning_saved == 0:
        print(
            "WARNING: reasoning was enabled but no reasoning_content was saved. "
            "Make sure the vLLM server is started with --reasoning-parser "
            "(e.g. --reasoning-parser qwen3); otherwise vLLM keeps thinking "
            "tokens inside content and message.reasoning stays empty."
        )


def _done_ids(path: str) -> Set[str]:
    """Ids of the samples already written to *path*.

    A run killed mid-write can leave a torn last line; it is trimmed so the
    next result is not appended to it.  Anything else that does not parse or
    carries no string ``id`` is an error: resuming past it would lose samples.
    """
    done: Set[str] = set()
    if not os.path.exists(path):
        return done
    end, last = 0, b""
    with open(path, "rb") as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                end += len(raw)
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                if raw.endswith(b"\n"):
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from None
                print(f"  {path}: dropping torn last line")
                break
            rid = row.get("id") if isinstance(row, dict) else None
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError(f"{path}:{line_no}: id must be a non-empty string")
            done.add(rid)
            end, last = end + len(raw), raw
    if end != os.path.getsize(path):
        with open(path, "r+b") as fh:
            fh.truncate(end)
    elif last and not last.endswith(b"\n"):
        with open(path, "ab") as fh:
            fh.write(b"\n")
    return done


if __name__ == "__main__":
    main()
