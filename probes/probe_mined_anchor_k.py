#!/usr/bin/env python3
"""Probe: pick K for anchor_policy=mined on your hardware, your data, your draft.

For every (max_length, batch_size) it mines real training samples through the
real SpecForge draft path and reports, per K, how many lockstep rounds the walk
takes and what each K costs:

  precise   blocked walk + spill repair.  Returns the anchors of today's dense
            `mined` (exact with respect to the table the draft measures).
  fallback  pooled lockstep: every segment walk minus its first node.  A sample
            of the chain, not the chain.

K=1 is the sequential walk, K=N the dense scan.  Each table starts with the
dense reference, timed the way the shipped miner runs it (one forward per sample
per chunk), so every speedup is against today's cost.  Every run writes
results.csv / results.md / report.txt under OUT_DIR.

Run from the repo root, in the SpecForge training environment, after filling in
the EDIT ME block:
  python probes/probe_mined_anchor_k.py                  # target stage, then draft stage
  python probes/probe_mined_anchor_k.py --selftest       # tiny random draft on the device it finds

The target stage runs in its own process(es), started for you: a plain process
for tp=1, torchrun for tp>1.  The target and the draft never share an NPU, and
the sweep can be re-run without loading the target again (hidden states are
cached under OUT_DIR/cache):
  python probes/probe_mined_anchor_k.py --stage target   # by hand; torchrun --nproc_per_node=TP when TP > 1
  python probes/probe_mined_anchor_k.py --stage draft    # reuses the cached hidden states
"""
from __future__ import annotations

import argparse
import csv
import functools
import gc
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
from bisect import bisect_right
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch

# ===========================================================================
# EDIT ME  (every entry can also be overridden on the command line)
# ===========================================================================
DATASET_PATH = "/path/to/train.jsonl"        # same format as data.train_data_path
TARGET_MODEL_PATH = "/path/to/Qwen3.6-35B-A3B"
DRAFT_CONFIG = "configs/qwen3.6-35b-a3b-domino-dflare-verifiedBase.json"   # "" if the checkpoint dir has config.json
DRAFT_MODEL_PATH = "/path/to/draft_checkpoint"   # HF dir, SpecForge run dir, or training_state.pt
RECIPE = ""        # optional training recipe (.yaml): its model/training settings are reused
STRATEGY = "domino"  # training.strategy of the draft (ignored when RECIPE names one)
TORCH_DTYPE = "bfloat16"
CHAT_TEMPLATE = "qwen3.5"
EMBEDDING_KEY = "model.language_model.embed_tokens.weight"
LM_HEAD_KEY = "lm_head.weight"

MAX_TRAIN_LENGTHS = [4096, 8192, 32768]
TRAIN_BATCH_SIZES = [1]        # per NPU, draft side
SCAN_RECORDS = 2000            # dataset records looked at per (length, batch)
MIN_SUPERVISED_TOKENS = 256    # a sample needs at least this many supervised tokens to be mined
PICK_MODE = "longest"          # longest = most supervised tokens; first = dataset order

TARGET_TP_SIZE = 2
TARGET_NPU_IDS = [0, 1]        # physical cards for the target stage; None = leave the shell's visibility alone
DRAFT_NPU_ID = None            # physical card for the draft stage; None = TARGET_NPU_IDS[0]
TARGET_BACKEND = "sglang"      # sglang = SpecForge's own offline capture; hf = transformers
TARGET_MEM_FRACTION = 0.8      # sglang mem_fraction_static
TARGET_ATTN_BACKEND = ""       # "" = ascend on NPU, flashinfer elsewhere
HIDDEN_STATES_PATH = ""        # prepared features (specforge_hidden_states_v1 dir); "" = run the target stage

# "N" is the supervised length of a sample: "N/24" cuts it into 24-position segments, "16" into 16 segments.
# "1" is one walk per sample (the sequential chain), the dense rows are K=N.
K_SWEEP = ["N/2", "N/4", "N/8", "N/16", "N/24", "N/32", "N/64", "256", "128", "64", "32", "16", "8", "4", "2", "1"]
VARIANTS = ["precise", "fallback"]
OUT_DIR = "probes/results/mined_anchor_k"

# --- memory ---
DENSE_CHUNK_CANDIDATES = 512   # training.anchor_mining_chunk_candidates; sizes the shipped dense row
HEAD_CHUNK_BLOCKS = 256        # training.anchor_mining_head_chunk_blocks (blocks per lm_head call)
CTX_KV_CACHE = True            # project the context K/V once per batch instead of once per forward
MASK_BUDGET_GB = 4.0           # cap on the bool attention masks of ONE forward
RESERVE_GB = 6.0               # device memory left to everything that is not a torch tensor
MEM_SAFETY = 1.25              # a forward may use at most 1/MEM_SAFETY of the memory the calibration calls free
MAX_BLOCKS_PER_FORWARD = 0     # >0 = hard cap on anchors per sample per forward
TIME_BUDGET_S = 1800.0         # per (length, batch, variant, K); 0 = unlimited. Cut rows are extrapolated.
REPEAT = 1                     # timed repeats per row (the best is kept)
TORCHRUN_PORT = 29517
DIST_TIMEOUT_MIN = 60

# ===========================================================================
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def log(msg: str) -> None:
    print("[probe] " + msg, flush=True)


# --------------------------------------------------------------------------- devices
def dev_type() -> str:
    """npu / cuda / cpu with SpecForge's priority (SPECFORGE_DEVICE, CUDA, NPU).

    torch_npu only registers ``torch.npu`` when something imports it, and this
    module asks before SpecForge does, so an installed package also counts.
    """
    named = os.environ.get("SPECFORGE_DEVICE", "").strip().lower()
    if named:
        return named
    if torch.cuda.is_available():
        return "cuda"
    if (hasattr(torch, "npu") and torch.npu.is_available()) or importlib.util.find_spec("torch_npu"):
        return "npu"
    return "cpu"


def set_device(index: int):
    kind = dev_type()
    if kind == "cpu":
        return torch.device("cpu")
    if not hasattr(torch, kind):
        importlib.import_module("torch_" + kind)
    getattr(torch, kind).set_device(index)
    return torch.device(kind, index)


def sync(device) -> None:
    if device is not None and device.type in ("npu", "cuda"):
        getattr(torch, device.type).synchronize(device)


def empty_cache(device) -> None:
    if device is not None and device.type in ("npu", "cuda"):
        getattr(torch, device.type).empty_cache()


def _accel(device) -> bool:
    return device is not None and device.type in ("npu", "cuda")


def peak_bytes(device) -> int:
    return getattr(torch, device.type).max_memory_allocated(device) if _accel(device) else 0


def alloc_bytes(device) -> int:
    return getattr(torch, device.type).memory_allocated(device) if _accel(device) else 0


def reset_peak(device) -> None:
    if _accel(device):
        getattr(torch, device.type).reset_peak_memory_stats(device)


def free_total_bytes(device):
    """(free, total) device bytes, or None when the backend cannot report it."""
    if not _accel(device):
        return None
    try:
        return getattr(torch, device.type).mem_get_info(device)
    except Exception:  # noqa: BLE001 - reporting only
        return None


def is_oom(exc: BaseException) -> bool:
    if "OutOfMemory" in type(exc).__name__:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "outofmemory" in msg


def gb(x: float) -> str:
    return "%.2f" % (x / 1e9)


# --------------------------------------------------------------------------- config + model
def build_cfg(args, length: int, batch: int):
    """A SpecForge run config holding what model assembly reads, nothing else."""
    from specforge.config import Config

    raw = Config.from_file(args.recipe).model_dump() if args.recipe else {"model": {}, "training": {}}
    model, training = raw.setdefault("model", {}), raw.setdefault("training", {})
    training.setdefault("strategy", args.strategy)
    model["target_model_path"] = args.target_model
    if args.draft_config:
        model["draft_model_config"] = args.draft_config
    if args.draft_model:
        model["draft_checkpoint_path"] = args.draft_model
    model.setdefault("trust_remote_code", True)
    model["torch_dtype"] = args.torch_dtype
    model["embedding_key"] = args.embedding_key
    model["lm_head_key"] = args.lm_head_key
    training["batch_size"] = batch
    training["anchor_policy"] = "mined"
    training["anchor_mining_chunk_candidates"] = args.dense_chunk
    training["anchor_mining_head_chunk_blocks"] = args.head_chunk_blocks
    if training.get("attention_backend") in (None, "flex_attention"):
        training["attention_backend"] = "sdpa"
    # The probe feeds the model directly, so present it as an offline run.
    raw["data"] = {"hidden_states_path": os.path.join(args.out_dir, "unused"), "max_length": length}
    raw.pop("deployment", None)
    return Config.model_validate(raw)


def build_model(cfg, device_index: int, allow_random: bool):
    """Assemble the training model through the providers `specforge train` uses."""
    from specforge.algorithms.builtin import builtin_algorithm_registry
    from specforge.modeling.target.target_utils import load_target_config
    from specforge.training.model_loading import resolve_draft_config

    set_device(device_index)
    os.environ["LOCAL_RANK"] = str(device_index)  # specforge places the draft on LOCAL_RANK's device
    if not cfg.model.draft_model_config and not cfg.model.draft_checkpoint_path:
        raise SystemExit("no draft architecture: set DRAFT_CONFIG, or DRAFT_MODEL_PATH to a checkpoint that has a config.json")
    if not cfg.model.draft_checkpoint_path:
        if not allow_random:
            raise SystemExit(
                "no draft checkpoint: set DRAFT_MODEL_PATH / --draft-model, or pass --allow-random-draft "
                "for a timing-only run (a random draft accepts nothing, so mu is ~1 and the chain "
                "touches nearly every position)."
            )
        log("WARNING: random draft weights: timing only, mu is ~1, acceptance is meaningless")
    provider = builtin_algorithm_registry().resolve(cfg.training.strategy).providers.model
    draft_config = resolve_draft_config(cfg, provider=provider.draft_config)
    draft_model = provider.build_draft(cfg, draft_config)
    tokenizer = None
    if provider.needs_input_tools(cfg, draft_model):
        from specforge.training.assembly import _load_text_tokenizer

        tokenizer = _load_text_tokenizer(cfg)
    target_config = load_target_config(
        cfg.model.target_model_path,
        cache_dir=cfg.model.cache_dir,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    parts = provider.build_training_model(cfg, draft_model, draft_config, target_config, tokenizer)
    parts.model.eval()
    parts.model.requires_grad_(False)
    return parts.model, draft_model, draft_config


def load_tokenizer(args):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)


# --------------------------------------------------------------------------- data
def iter_lines(path: str):
    """(index, text) of every record, in file order; jsonl, jsonl.gz, or a JSON array."""
    import gzip

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        head = fh.read(1)
        fh.seek(0)
        if head == "[":
            for i, rec in enumerate(json.load(fh)):
                if isinstance(rec, dict):
                    yield i, rec
            return
        for i, line in enumerate(fh):
            line = line.strip()
            if line:
                yield i, line


def _turns(rec: dict) -> list:
    turns = rec.get("conversations") or rec.get("messages") or []
    return turns if isinstance(turns, list) else []


def response_chars(rec) -> int:
    """Cheap stand-in for the supervised length, used to rank before tokenizing."""
    if isinstance(rec, str):
        return len(rec)
    if "input_ids" in rec:
        return len(rec["input_ids"])
    total = 0
    for turn in _turns(rec):
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or turn.get("from") or "").lower()
        if role in ("assistant", "gpt"):
            content = turn.get("content") or turn.get("value") or ""
            if isinstance(content, str):
                total += len(content)
    return total


def parse_record(tokenizer, template, rec, max_length: int, train_only_last_turn: bool):
    """(input_ids, loss_mask) of one record, tokenized the way training tokenizes it."""
    from specforge.data.preprocessing import preprocess_conversations

    if isinstance(rec, str):
        out = preprocess_conversations(
            tokenizer, [rec], template, max_length, is_preformatted=True,
            train_only_last_turn=train_only_last_turn, tools=[[]],
        )
    elif "input_ids" in rec and "loss_mask" in rec:
        ids = torch.as_tensor(list(rec["input_ids"]), dtype=torch.long)[:max_length]
        return ids, torch.as_tensor(list(rec["loss_mask"]), dtype=torch.long)[:max_length]
    elif _turns(rec):
        tools = rec.get("tools")
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError:
                tools = None
        out = preprocess_conversations(
            tokenizer, [_turns(rec)], template, max_length,
            train_only_last_turn=train_only_last_turn,
            tools=[tools if isinstance(tools, list) else []],
        )
    elif isinstance(rec.get("text"), str):
        out = preprocess_conversations(
            tokenizer, [rec["text"]], template, max_length, is_preformatted=True,
            train_only_last_turn=train_only_last_turn, tools=[[]],
        )
    else:
        return None
    if not out["input_ids"]:
        return None
    return out["input_ids"][0][0], out["loss_mask"][0][0]


def make_sample(index: int, ids, mask) -> dict:
    from specforge.algorithms.common.dflash_family_model import _supervised_spans

    spans = _supervised_spans((mask > 0.5).to(torch.float32))
    return {
        "index": index,
        "input_ids": ids,
        "loss_mask": mask.to(torch.float32),
        "spans": spans,
        "mine": [(a, b) for a, b in spans if b - a >= 2],   # spans that can hold an anchor
        "n_sup": int(mask.sum()),
    }


def select_samples(args, tokenizer, length: int, batch: int) -> List[dict]:
    """The samples of one (length, batch), picked and tokenized with the training pipeline."""
    from specforge.data.template import TEMPLATE_REGISTRY

    template = TEMPLATE_REGISTRY.get(args.chat_template)
    last_only = args.train_only_last_turn
    chosen: List[dict] = []
    counted = {"failed": 0, "short": 0}

    def take(index, text):
        try:
            rec = json.loads(text) if isinstance(text, str) else text
            if not isinstance(rec, dict):
                return
            parsed = parse_record(tokenizer, template, rec, length, last_only)
            if parsed is not None and int(parsed[1].sum()) >= args.min_supervised:
                chosen.append(make_sample(index, *parsed))
            else:
                counted["short"] += 1
        except Exception as exc:  # noqa: BLE001 - one bad record must not stop the probe
            counted["failed"] += 1
            log("record %d skipped (%s: %s)" % (index, type(exc).__name__, str(exc)[:120]))

    records = list(itertools.islice(iter_lines(args.dataset), args.scan_records))
    if args.pick == "first":
        for index, text in records:
            take(index, text)
            if len(chosen) >= batch:
                break
    else:
        ranked = []
        for index, text in records:
            try:
                ranked.append((-response_chars(json.loads(text) if isinstance(text, str) else text), index))
            except Exception:  # noqa: BLE001 - an unrankable record is simply never picked
                continue
        ranked.sort()
        log("ranked %d records; tokenizing the longest candidates first" % len(ranked))
        by_index = dict(records)
        cursor, step = 0, max(4 * batch, 16)
        while len(chosen) < batch and cursor < len(ranked):
            for _, index in ranked[cursor : cursor + step]:
                take(index, by_index[index])
            cursor += step
        chosen = sorted(chosen, key=lambda s: (-s["n_sup"], s["index"]))[:batch]
    if counted["failed"]:
        log("%d records could not be tokenized" % counted["failed"])
    if len(chosen) < batch:
        log("WARNING: only %d of %d samples have >= %d supervised tokens at max_length=%d (%d records were shorter)" % (
            len(chosen), batch, args.min_supervised, length, counted["short"]))
        if not chosen:
            log("WARNING: no record has %d+ supervised tokens. Either the dataset is prompt-only (empty assistant" % (
                args.min_supervised))
            log("         turns, as in a regeneration source; use the regenerated responses instead) or")
            log("         MIN_SUPERVISED_TOKENS / --min-supervised is too high for it")
    for s in chosen:
        log("sample %d: %d tokens, %d supervised, %d mining spans" % (
            s["index"], s["input_ids"].numel(), s["n_sup"], len(s["mine"])))
    return chosen


def samples_from_offline_dir(args, length: int, batch: int) -> List[dict]:
    """Samples from a specforge_hidden_states_v1 directory (prepare_hidden_states.py output)."""
    from specforge.data.preprocessing import list_local_files

    files = list_local_files(args.hidden_states)
    if not files:
        raise SystemExit("no feature files under %s" % args.hidden_states)
    pool = []
    for path in files[: max(batch, args.scan_records)]:
        raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        ids, mask = raw["input_ids"][:length], raw["loss_mask"][:length]
        if int(mask.sum()) < 2:
            continue
        hidden = raw["hidden_states"]
        s = make_sample(len(pool), ids, mask)
        s["hidden"] = (hidden if hidden.dim() == 2 else hidden[0])[:length].to(getattr(torch, args.torch_dtype))
        pool.append(s)
    pool.sort(key=lambda s: (-s["n_sup"], s["index"]))
    return pool[:batch]


# --------------------------------------------------------------------------- hidden-state cache
def fingerprint(args, length: int, batch: int) -> str:
    def stamp(path):
        path = os.path.abspath(path)
        try:
            st = os.stat(path)
            return [path, st.st_size, int(st.st_mtime)]
        except OSError:
            return [path]

    key = {
        "dataset": stamp(args.dataset), "target": stamp(args.target_model),
        # the tap layers live in the draft config: the file, or the checkpoint's config.json
        "draft_config": stamp(args.draft_config or os.path.join(args.draft_model, "config.json")),
        "backend": args.target_backend, "tap": args.tap_offset, "length": length, "batch": batch,
        "scan": args.scan_records, "pick": args.pick, "template": args.chat_template,
        "min_sup": args.min_supervised, "last_only": args.train_only_last_turn, "version": 5,
    }
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def cache_path(args, length: int, batch: int) -> str:
    return os.path.join(args.out_dir, "cache", fingerprint(args, length, batch), "len%d_bs%d.pt" % (length, batch))


def load_cache(args, length: int, batch: int) -> Optional[List[dict]]:
    path = cache_path(args, length, batch)
    if not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["samples"]
    except Exception as exc:  # noqa: BLE001 - an unreadable cache is simply recomputed
        log("cache %s unreadable (%s); recomputing" % (path, str(exc)[:120]))
        return None


def save_cache(args, length: int, batch: int, samples: List[dict]) -> str:
    path = cache_path(args, length, batch)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"length": length, "batch": batch, "samples": samples}, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


# --------------------------------------------------------------------------- target stage
def find_layers(model):
    for path in ("model.layers", "model.model.layers", "model.language_model.layers", "transformer.h"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return obj, path
    raise RuntimeError("could not locate the decoder layer list on the target model")


@contextmanager
def cuda_shim():
    """The offline capture backend asks torch.cuda for the current device; answer it on NPU."""
    if dev_type() != "npu":
        yield
        return
    saved = torch.cuda.current_device
    torch.cuda.current_device = torch.npu.current_device
    try:
        yield
    finally:
        torch.cuda.current_device = saved


class Target:
    """Teacher-forced target forward; one sample at a time, returns [S, taps * H] on the CPU in TORCH_DTYPE."""

    def __init__(self, args, layer_ids: List[int], max_len: int, tp_size: int):
        self.layer_ids = layer_ids
        self.dtype = getattr(torch, args.torch_dtype)
        if args.target_backend == "sglang":
            self._build_sglang(args, max_len, tp_size)
        else:
            self._build_hf(args)
        self.device = set_device(int(os.environ.get("LOCAL_RANK", "0")))

    def _build_sglang(self, args, max_len, tp_size):
        from specforge.offline_capture import load_offline_capture

        backend = args.target_attn_backend or ("ascend" if dev_type() == "npu" else "flashinfer")
        log("loading the target with SGLang (tp=%d, attention_backend=%s, mem_fraction=%.2f)" % (
            tp_size, backend, args.target_mem_fraction))
        with cuda_shim():
            self.cap = load_offline_capture(
                args.target_model,
                torch_dtype=self.dtype,
                trust_remote_code=True,
                attention_backend=backend,
                mem_fraction_static=args.target_mem_fraction,
                context_length=max_len + 64,
                disable_radix_cache=True,
                ep_size=1,
                max_running_requests=1,
                max_total_tokens=max_len + 64,
            )
        self.cap.set_capture_layers(list(self.layer_ids), capture_method="dflash")
        self.mode = "sglang"

    def _build_hf(self, args):
        from transformers import AutoModelForCausalLM

        kwargs = dict(dtype=self.dtype, trust_remote_code=True)
        if args.target_load == "tp":
            kwargs["tp_plan"] = "auto"
        elif dev_type() != "cpu":
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {i: "44GiB" for i in range(getattr(torch, dev_type()).device_count())}
        self.model = AutoModelForCausalLM.from_pretrained(args.target_model, **kwargs).eval()
        layers, path = find_layers(self.model)
        log("hf target: %d decoder layers at %s; tapping the OUTPUT of layers %s" % (
            len(layers), path, self.layer_ids))
        for idx in self.layer_ids:
            if idx + args.tap_offset >= len(layers):
                raise SystemExit("target_layer_ids %d is out of range for %d layers" % (idx, len(layers)))
        self.taps: Dict[int, object] = {}

        def hook(idx):
            def fn(module, args_, output):
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                if hasattr(tensor, "full_tensor"):  # DTensor under tp_plan
                    tensor = tensor.full_tensor()
                self.taps[idx] = tensor
            return fn

        for idx in self.layer_ids:
            layers[idx + args.tap_offset].register_forward_hook(hook(idx))
        self.mode = "hf"

    def run(self, ids, loss):
        ids = ids.to(self.device)
        if self.mode == "sglang":
            out = self.cap.capture(
                input_ids=ids[None],
                attention_mask=torch.ones(1, ids.numel(), dtype=torch.long, device=self.device),
                loss_mask=loss[None].to(self.device),
            )
            hidden = out.hidden_states[0]
        else:
            self.taps.clear()
            with torch.no_grad():
                self.model(input_ids=ids[None], use_cache=False)
            hidden = torch.cat([self.taps[i] for i in self.layer_ids], dim=-1)[0]
        return hidden.detach().to("cpu", dtype=self.dtype).contiguous()

    def close(self) -> None:
        for name in ("cap", "model"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        empty_cache(self.device)


def run_target_stage(args) -> int:
    """Capture the hidden states of every (length, batch) whose cache is missing or stale."""
    import torch.distributed as dist

    from specforge.distributed import destroy_distributed, init_distributed, is_tp_rank_0

    init_distributed(timeout=args.dist_timeout, tp_size=args.target_tp)
    if dist.get_world_size() != args.target_tp:
        raise SystemExit("launch the target stage with --nproc_per_node=%d" % args.target_tp)
    plan = []
    try:
        todo = [(l, b) for l in args.lengths for b in args.batches if load_cache(args, l, b) is None]
        if todo:
            draft_json = args.draft_config or os.path.join(args.draft_model, "config.json")
            with open(draft_json, encoding="utf-8") as fh:
                layer_ids = list(json.load(fh)["dflash_config"]["target_layer_ids"])
            tokenizer = None
            for length, batch in todo:
                if args.hidden_states:
                    samples = samples_from_offline_dir(args, length, batch)
                else:
                    tokenizer = tokenizer or load_tokenizer(args)
                    samples = select_samples(args, tokenizer, length, batch)
                plan.append((length, batch, samples))
            # Nothing eligible means the target would be loaded for nothing: stop before the 35 GB land.
            empty = ["len%d/bs%d" % (l, b) for l, b, samples in plan if not samples]
            if empty:
                raise SystemExit(
                    "no sample with %d+ supervised tokens for %s; fix --dataset (it must carry the "
                    "responses) or lower --min-supervised" % (args.min_supervised, ", ".join(empty)))
            target = Target(args, layer_ids, max(args.lengths), args.target_tp)
            for length, batch, samples in plan:
                for s in samples:
                    t0 = time.perf_counter()
                    s["hidden"] = target.run(s["input_ids"], s["loss_mask"])
                    log("captured sample %d: %d tokens in %.1fs" % (
                        s["index"], s["input_ids"].numel(), time.perf_counter() - t0))
                if is_tp_rank_0():
                    path = save_cache(args, length, batch, samples)
                    log("wrote %s (%.2f GB of hidden states)" % (
                        path, sum(s["hidden"].numel() * s["hidden"].element_size() for s in samples) / 1e9))
                dist.barrier()
            target.close()
        else:
            log("every hidden-state cache is present; nothing to capture")
    finally:
        destroy_distributed()
    return 0


def forward_argv() -> List[str]:
    """The user's command line, minus the stage selector."""
    argv, skip = [], False
    for token in sys.argv[1:]:
        if skip:
            skip = False
        elif token == "--stage":
            skip = True
        elif not token.startswith("--stage="):
            argv.append(token)
    return argv


def launch_stage(args, stage: str, cards=None, torchrun: bool = False, extra=()) -> int:
    """Run a stage in a fresh process, so its memory is gone before the next stage loads.

    `cards` are physical device ids: the child sees only those, so its device 0 is cards[0].
    A one-process target stage gets the environment torchrun would have given it.
    """
    tail = [os.path.abspath(__file__), "--stage", stage, *forward_argv(), *extra]
    env = dict(os.environ)
    if torchrun:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=%d" % args.target_tp,
               "--master_port=%d" % args.torchrun_port, *tail]
    else:
        cmd = [sys.executable, *tail]
        if stage == "target":
            env.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
                       MASTER_PORT=str(args.torchrun_port))
    if cards and dev_type() != "cpu":
        name = "ASCEND_RT_VISIBLE_DEVICES" if dev_type() == "npu" else "CUDA_VISIBLE_DEVICES"
        env[name] = ",".join(str(v) for v in cards)
        env.pop("CUDA_VISIBLE_DEVICES" if name.startswith("ASCEND") else "ASCEND_RT_VISIBLE_DEVICES", None)
        where = "physical cards %s, %s only" % (",".join(str(v) for v in cards), name)
    else:
        where = "the shell's device visibility"
    log("launching the %s stage (%s): %s" % (stage, where, " ".join(cmd)))
    return subprocess.call(cmd, env=env)


# --------------------------------------------------------------------------- context K/V cache
def _cached_qkv(attn, k_ctx, v_ctx, hidden_states, target_hidden, position_embeddings):
    """Stock Qwen3DFlashAttention._compute_qkv with the context K/V looked up instead of projected."""
    from specforge.modeling.draft.dflash import apply_rotary_pos_emb, apply_vha_premix

    bsz, q_len = hidden_states.shape[:-1]
    ctx_len = k_ctx.shape[2]
    q = attn.q_proj(hidden_states).view(bsz, q_len, -1, attn.head_dim)
    if attn.vha:
        q = apply_vha_premix(q, attn.vha_premix)
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(bsz, q_len, -1, attn.head_dim)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos[:, ctx_len:], sin[:, ctx_len:])
    k = torch.cat([k_ctx, k], dim=2)
    v = torch.cat([v_ctx, v], dim=2)
    if attn.num_sinks:
        sink_k = attn.sink_k.to(k.dtype).permute(1, 0, 2).unsqueeze(0).expand(k.shape[0], -1, -1, -1)
        sink_v = attn.sink_v.to(v.dtype).permute(1, 0, 2).unsqueeze(0).expand(v.shape[0], -1, -1, -1)
        k = torch.cat([k, sink_k], dim=2)
        v = torch.cat([v, sink_v], dim=2)
    return q, k, v


class CtxKVCache:
    """Per-layer K/V of the context (positions < S), projected once per batch.

    A probe forward only needs K/V for its own block rows, yet the stock path
    re-projects all S context positions in every layer on every call.  The cache
    holds exactly what the stock ``_compute_qkv`` produced for those positions,
    so a cached forward is the stock forward with two projections skipped.
    """

    def __init__(self, model, ids, hidden, mask, anchors):
        from specforge.modeling.draft.dflash import Qwen3DFlashAttention

        self.attns = [layer.self_attn for layer in model.draft_model.layers]
        self.usable = all(isinstance(a, Qwen3DFlashAttention) and a.hca is None for a in self.attns)
        self.k: List = []
        self.v: List = []
        if not self.usable:
            return
        seq_len, store = ids.shape[1], []

        def capture(attn):
            orig = attn._compute_qkv

            def fn(hidden_states, target_hidden, position_embeddings):
                q, k, v = orig(hidden_states, target_hidden, position_embeddings)
                store.append((k[:, :, :seq_len].contiguous(), v[:, :, :seq_len].contiguous()))
                return q, k, v

            return fn

        for a in self.attns:
            a._compute_qkv = capture(a)
        try:
            with torch.no_grad():
                model._forward_draft_blocks(
                    input_ids=ids, hidden_states=hidden, loss_mask=mask, anchor_positions=anchors,
                    block_keep_mask=torch.ones(anchors.shape, dtype=torch.bool, device=ids.device),
                )
        finally:
            self.unpatch()
        self.k = [pair[0] for pair in store]
        self.v = [pair[1] for pair in store]
        self.usable = len(self.k) == len(self.attns)

    def patch(self) -> None:
        for a, k, v in zip(self.attns, self.k, self.v):
            a._compute_qkv = functools.partial(_cached_qkv, a, k, v)

    def unpatch(self) -> None:
        for a in self.attns:
            if "_compute_qkv" in a.__dict__:
                del a._compute_qkv

    def nbytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(self.k, self.v))


# --------------------------------------------------------------------------- oracles
class TableOracle:
    """Stop tables without a model (self-test).  stops[b][pos, k]: slot k stops the block."""

    device = None

    def __init__(self, stops, anchorable, shift: int, block_size: int, max_blocks: int = 1 << 30):
        self.stops, self.anch, self.block_size = stops, anchorable, block_size
        self.B = len(stops)
        self.max_blocks = max_blocks
        self.known: List[Dict[int, Tuple[int, bool]]] = [dict() for _ in range(self.B)]
        self.max_pos = [-1] * self.B
        self.blocks = 0
        self.forwards = 0

    def get(self, b: int, pos: int):
        row = self.known[b].get(pos)
        return row if row is not None else (0, False)

    def probe_batch(self, positions) -> None:
        fresh = []
        for b, plist in enumerate(positions):
            fresh.append([p for p in dict.fromkeys(plist)
                          if p not in self.known[b] and 0 <= p < self.stops[b].shape[0]])
        while any(fresh):
            take = [row[: self.max_blocks] for row in fresh]
            fresh = [row[self.max_blocks :] for row in fresh]
            for b, row in enumerate(take):
                for p in row:
                    hits = self.stops[b][p].nonzero()[0]
                    self.known[b][p] = (self.block_size if len(hits) == 0 else int(hits[0]), bool(self.anch[b][p]))
                    self.max_pos[b] = max(self.max_pos[b], p)
                self.blocks += len(row)
            self.forwards += 1


class MiningOracle:
    """Batched successor oracle over the real draft path.

    ``_evaluate`` is the body of ``OnlineDFlashModel._mine_anchor_positions`` (one
    ``_forward_draft_blocks`` call, then ``_mining_proposal_ids``), so a probed row
    is what training would compute for it.  Rows are cached per position.
    """

    def __init__(self, model, ids, hidden, mask, max_blocks: int, ctx: Optional[CtxKVCache] = None,
                 per_sample: bool = False, head_blocks: int = 256):
        self.model, self.device, self.ctx = model, ids.device, ctx
        self.ids, self.hidden, self.mask = ids, hidden, mask
        self.B, self.S = ids.shape
        self.block_size = int(model.block_size)
        self.shift = int(model._mining_label_shift())
        self.first_slot = 1 - self.shift
        self.max_blocks = max(1, int(max_blocks))
        self.per_sample = per_sample
        self._head_blocks = head_blocks
        self.known: List[Dict[int, Tuple[int, bool]]] = [dict() for _ in range(self.B)]
        self.max_pos = [-1] * self.B
        self.blocks = 0
        self.forwards = 0
        self._slots = torch.arange(self.block_size, device=self.device)
        self.fill = []   # a valid anchor per sample, used to pad ragged rows
        for b in range(self.B):
            hot = (mask[b] > 0.5).nonzero()
            self.fill.append(int(hot[0]) if hot.numel() else 0)

    def _evaluate(self, ids, hidden, mask, cand, proposals: bool = False):
        model, bs, S = self.model, self.block_size, ids.shape[1]
        bsz, n = cand.shape
        # a batched forward spreads the lm_head chunk over the samples, so rows per call stay put
        model.anchor_mining_head_chunk_blocks = self._head_blocks if self.per_sample else max(
            1, self._head_blocks // self.B)
        with torch.no_grad():
            _, _, out = model._forward_draft_blocks(
                input_ids=ids, hidden_states=hidden, loss_mask=mask, anchor_positions=cand,
                block_keep_mask=torch.ones(bsz, n, dtype=torch.bool, device=self.device),
            )
            hidden4d = out.reshape(bsz, n, bs, -1)
            label_pos = cand.unsqueeze(-1) + self._slots.view(1, 1, -1) + self.shift
            safe = label_pos.clamp(max=S - 1)
            gather = ids.unsqueeze(1).expand(-1, n, -1)
            target_ids = torch.gather(gather, 2, safe)
            prev_ids = torch.gather(gather, 2, (cand.unsqueeze(-1) + self._slots.view(1, 1, -1)).clamp(max=S - 1))
            warmup_ids = None
            warmup_len = int(model._correction_warmup_len())
            if warmup_len > 0:
                offs = torch.arange(-warmup_len, 0, device=self.device).view(1, 1, -1)
                warmup_ids = torch.gather(gather, 2, (cand.unsqueeze(-1) + offs).clamp(min=0))
            predicted = model._mining_proposal_ids(hidden4d, target_ids, prev_ids, warmup_ids)
            if proposals:
                return predicted
            censored = (label_pos >= S) | (torch.gather(mask.unsqueeze(1).expand(-1, n, -1), 2, safe) <= 0.5)
            stop = (predicted != target_ids) | censored
            stop[:, :, : self.first_slot] = False
            has = stop.any(dim=-1)
            first = torch.where(has, stop.to(torch.int8).argmax(dim=-1), torch.full_like(has, bs, dtype=torch.int8))
        return first.to("cpu"), (~censored[:, :, self.first_slot]).to("cpu")

    def _run(self, ids, hidden, mask, cand):
        if self.ctx is None:
            return self._evaluate(ids, hidden, mask, cand)
        self.ctx.patch()
        try:
            return self._evaluate(ids, hidden, mask, cand)
        finally:
            self.ctx.unpatch()

    def _forward(self, take: List[List[int]]) -> None:
        if self.per_sample:
            for b, row in enumerate(take):
                if not row:
                    continue
                cand = torch.tensor([row], dtype=torch.long, device=self.device)
                step, ok = self._run(self.ids[b : b + 1], self.hidden[b : b + 1], self.mask[b : b + 1], cand)
                self._record(b, row, step[0].tolist(), ok[0].tolist())
                self.blocks += len(row)
                self.forwards += 1
            return
        width = max(len(row) for row in take)
        cand = torch.zeros(self.B, width, dtype=torch.long)
        for b, row in enumerate(take):
            if row:   # ragged rows repeat their first anchor: a duplicate block changes nothing
                cand[b, : len(row)] = torch.tensor(row, dtype=torch.long)
                cand[b, len(row) :] = row[0]
        step, ok = self._run(self.ids, self.hidden, self.mask, cand.to(self.device))
        for b, row in enumerate(take):
            self._record(b, row, step[b].tolist(), ok[b].tolist())
            self.blocks += len(row)
        self.forwards += 1

    def _record(self, b: int, plist: Sequence[int], step, ok) -> None:
        known = self.known[b]
        for i, p in enumerate(plist):
            known[p] = (int(step[i]), bool(ok[i]))
            if p > self.max_pos[b]:
                self.max_pos[b] = p

    def probe_batch(self, positions) -> None:
        fresh = []
        for b, plist in enumerate(positions):
            fresh.append([p for p in dict.fromkeys(plist) if p not in self.known[b] and 0 <= p < self.S])
        while any(fresh):
            take = [row[: self.max_blocks] for row in fresh]
            fresh = [row[self.max_blocks :] for row in fresh]
            self._forward(take)

    def probe_shape(self, n: int, per_sample: bool = False) -> None:
        """One forward of a given shape for the memory calibration: n anchors in every sample."""
        stock, self.per_sample = self.per_sample, per_sample
        try:
            self._forward([[self.fill[b]] * n for b in range(self.B)])
        finally:
            self.per_sample = stock

    def get(self, b: int, pos: int):
        row = self.known[b].get(pos)
        return row if row is not None else (0, False)

    def proposals(self, b: int, pos: int) -> List[int]:
        """Every proposal of one block (self-test only)."""
        cand = torch.tensor([[pos]], dtype=torch.long, device=self.device)
        return self._evaluate(self.ids[b : b + 1], self.hidden[b : b + 1], self.mask[b : b + 1], cand,
                              proposals=True)[0, 0].tolist()


# --------------------------------------------------------------------------- walks
def split_counts(sizes: Sequence[int], total: int) -> List[int]:
    """Spread `total` segments over the spans in proportion to their sizes, at least one each."""
    n = len(sizes)
    total = max(n, min(int(total), sum(sizes)))
    base = float(sum(sizes))
    counts = [max(1, int(round(total * s / base))) for s in sizes]
    while sum(counts) > total:
        i = max(range(n), key=lambda j: counts[j])
        if counts[i] <= 1:
            break
        counts[i] -= 1
    while sum(counts) < total:
        i = max(range(n), key=lambda j: sizes[j] / counts[j])
        counts[i] += 1
    return counts


def plan_segments(spans: Sequence[Tuple[int, int]], mode: str, value: int) -> List[Tuple[int, int, int]]:
    """(span, lo, hi) segments covering the spans: "width" = value positions each, "count" = value in total.

    Fewer walks than spans ("count" below the number of spans) still gives one segment per
    span; the walk then runs them in `value` lanes, one after another (see _lockstep).
    """
    sizes = [b - a for a, b in spans]
    if mode == "width":
        counts = [-(-n // value) for n in sizes]
    elif value < len(sizes):
        counts = [1] * len(sizes)
    else:
        counts = split_counts(sizes, value)
    out = []
    for p, (a, _) in enumerate(spans):
        for i in range(counts[p]):
            lo = a + sizes[p] * i // counts[p]
            hi = a + sizes[p] * (i + 1) // counts[p]
            if hi > lo:
                out.append((p, lo, hi))
    return out


def _lockstep(segs, known, shift: int, lanes: int = 0):
    """Phase 1: every walk advances one probe per round until it leaves its segment.

    A lane is one walk; with fewer lanes than segments a lane takes the segments
    of the lane in turn, so one lane is the plain sequential walk over all spans.
    """
    lanes = max(1, min(lanes or len(segs), len(segs)))
    todo = [list(segs[i::lanes]) for i in range(lanes)]
    live = [q[0] for q in todo]
    while any(s is not None for s in live):
        res = yield [s["head"] for s in live if s is not None]
        known.update(res)
        for i, s in enumerate(live):
            if s is None:
                continue
            x = s["head"]
            row = res.get(x)
            if row is not None and row[1]:
                s["chain"].append(x)
                nx = x + row[0] + shift
                # a chain that does not advance is dropped; so is the span's last position, which
                # has no supervised label and therefore can never be an anchor
                s["head"] = nx if x < nx < min(s["hi"], s["end"] - 1) else None
            else:
                s["head"] = None  # unprobed, or the span's last position: there is no next anchor
            if s["head"] is None:
                todo[i].pop(0)
                live[i] = todo[i][0] if todo[i] else None


def _segs(spans, segments):
    return [dict(p=p, lo=lo, hi=hi, end=spans[p][1], head=lo, chain=[]) for p, lo, hi in segments]


def _chain_from(known, start: int, end: int, shift: int) -> List[int]:
    out, x = [], start
    while x < end - 1:
        row = known.get(x)
        if row is None or not row[1]:
            break
        out.append(x)
        nx = x + row[0] + shift
        if nx <= x:
            break
        x = nx
    return out


def walk_exact(spans, segments, shift: int, lanes: int = 0):
    """Precise variant: the per-span chains of the dense miner.

    Phase 1  segment walks in lockstep (`lanes` concurrent walks over the segments).
    Phase 2  each segment's entry is guessed from the previous segment's last node;
             a wrong guess starts a repair walk that spills past boundaries until
             it merges into one of the span's local chains.
    Phase 3  stitch: follow each span from its start over known rows, probing the
             remaining gaps of all spans in parallel.
    """
    known: Dict[int, Tuple[int, bool]] = {}
    segs = _segs(spans, segments)
    yield from _lockstep(segs, known, shift, lanes)

    groups: Dict[int, List[int]] = {}
    for j, s in enumerate(segs):
        groups.setdefault(s["p"], []).append(j)
    members = [set(s["chain"]) for s in segs]
    index = {p: ([segs[j]["lo"] for j in idxs], idxs) for p, idxs in groups.items()}
    repair = {}
    for idxs in groups.values():
        for a in range(1, len(idxs)):
            j, prev = idxs[a], idxs[a - 1]
            ch = segs[prev]["chain"]
            last = ch[-1]
            guess = last + known[last][0] + shift if ch else segs[j]["lo"]
            if guess < segs[j]["end"] - 1 and guess not in members[j]:   # the last position is never an anchor
                repair[j] = guess
    while repair:
        res = yield list(repair.values())
        known.update(res)
        follow = {}
        for j, x in repair.items():
            row = res.get(x)
            if row is None or not row[1]:
                continue
            nx = x + row[0] + shift
            if nx <= x or nx >= segs[j]["end"] - 1:
                continue
            ahead = known.get(nx)
            if ahead is not None and not ahead[1]:
                continue
            los, idxs = index[segs[j]["p"]]
            i = bisect_right(los, nx) - 1
            if i >= 0 and nx in members[idxs[i]]:
                continue  # merged into a local chain of the same span
            follow[j] = nx
        repair = follow

    chains = [[] for _ in spans]
    cur = {p: spans[p][0] for p in range(len(spans))}
    while True:
        need = []
        for p in list(cur):
            end = spans[p][1]
            x = cur[p]
            while True:
                if x >= end - 1:
                    del cur[p]
                    break
                row = known.get(x)
                if row is None:
                    need.append(p)
                    break
                if not row[1]:
                    del cur[p]
                    break
                chains[p].append(x)
                x = cur[p] = x + row[0] + shift
                if x <= chains[p][-1]:
                    del cur[p]
                    break
        if not need:
            break
        res = yield [cur[p] for p in need]
        known.update(res)
        for p in need:
            if cur[p] not in res:
                del cur[p]
    return chains


def walk_pool(spans, segments, shift: int, lanes: int = 0):
    """Fallback variant: phase 1 only; a span's pool is its segment walks minus their first nodes."""
    known: Dict[int, Tuple[int, bool]] = {}
    segs = _segs(spans, segments)
    yield from _lockstep(segs, known, shift, lanes)
    pools = [[] for _ in spans]
    for s in segs:
        pools[s["p"]].extend(s["chain"][1:])
    return pools


def walk_dense(spans, seq_len: int, shift: int, chunk: int):
    """Today's miner: every candidate from the first supervised position to the end, in chunks."""
    known: Dict[int, Tuple[int, bool]] = {}
    start = spans[0][0]
    for i in range(start, seq_len, chunk):
        res = yield list(range(i, min(i + chunk, seq_len)))
        known.update(res)
    return [_chain_from(known, a, b, shift) for a, b in spans]


def parse_ks(tokens: Sequence[str], n: int) -> List[Tuple[str, str, int]]:
    """Sweep tokens -> [(label, mode, value)], first occurrence wins.

    "N/24" is 24-position segments, "16" is 16 walks; a count above the sample's
    length is clamped per sample while its label stays the token.
    """
    out, seen = [], set()
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        try:
            if "/" in tok:
                num, den = tok.upper().split("/", 1)
                if num != "N" or int(float(den)) <= 0:
                    raise ValueError
                label, mode, value = "N/%d" % int(float(den)), "width", int(float(den))
            else:
                if int(float(tok)) <= 0:
                    raise ValueError
                label, mode, value = str(int(float(tok))), "count", max(1, min(n, int(float(tok))))
        except ValueError:
            raise SystemExit("bad K token %r (use N/<divisor> or a positive integer)" % tok) from None
        if label not in seen:
            seen.add(label)
            out.append((label, mode, value))
    return out


# --------------------------------------------------------------------------- driver
def drive(oracle, gens, time_budget_s: float, label: str):
    """Advance every walk generator one round at a time over one batched oracle."""
    stats = {"rounds": 0, "forwards": 0, "blocks": 0, "wall_s": 0.0, "probe_s": 0.0,
             "truncated": False, "max_blocks": oracle.max_blocks}
    n = len(gens)
    results: List[Optional[list]] = [None] * n
    started, alive = [False] * n, [True] * n
    pending: List[Optional[dict]] = [None] * n
    device = getattr(oracle, "device", None)
    stall = 0
    sync(device)
    t_start = time.perf_counter()
    while any(alive):
        requests = []
        for i, gen in enumerate(gens):
            if not alive[i]:
                continue
            try:
                req = gen.send(pending[i]) if started[i] else next(gen)
                started[i] = True
                requests.append((i, list(req)))
            except StopIteration as stop:
                alive[i] = False
                results[i] = stop.value
        pending = [None] * n
        if not requests:
            break
        positions = [[] for _ in range(oracle.B)]
        for i, req in requests:
            positions[i].extend(req)
        before_f, before_b = oracle.forwards, oracle.blocks
        t0 = time.perf_counter()
        try:
            oracle.probe_batch(positions)
        except Exception as exc:  # noqa: BLE001 - OOM is the one failure worth retrying
            if not is_oom(exc):
                raise
            recovered = False
            for _ in range(12):
                empty_cache(device)
                oracle.max_blocks = max(1, oracle.max_blocks // 2)
                log("OOM in %s; retrying with %d anchors per forward" % (label, oracle.max_blocks))
                try:
                    oracle.probe_batch(positions)
                    recovered = True
                    break
                except Exception as retry_exc:  # noqa: BLE001
                    if not is_oom(retry_exc):
                        raise
            if not recovered:
                stats["truncated"] = True
                log("OOM in %s even at 1 anchor per forward; abandoning this K" % label)
                break
            stats["max_blocks"] = oracle.max_blocks
        sync(device)
        stats["probe_s"] += time.perf_counter() - t0
        stats["forwards"] += oracle.forwards - before_f
        stats["blocks"] += oracle.blocks - before_b
        if oracle.forwards > before_f:
            stats["rounds"] += 1
            stall = 0
        else:
            stall += 1
            if stall > 1000:
                raise RuntimeError("%s: 1000 rounds without a single probe" % label)
        for i, req in requests:
            pending[i] = {p: oracle.get(i, p) for p in req}
        if time_budget_s and (time.perf_counter() - t_start) > time_budget_s:
            stats["truncated"] = True
            log("time budget hit during %s after %d rounds" % (label, stats["rounds"]))
            break
    sync(device)
    stats["wall_s"] = time.perf_counter() - t_start
    return stats, results


def timed(oracle_of, walker_of, time_budget_s: float, label: str, repeat: int):
    """Best of `repeat` timed runs; every run starts from a fresh oracle."""
    best = None
    for _ in range(max(1, repeat)):
        oracle = oracle_of()
        reset_peak(oracle.device)
        stats, results = drive(oracle, [walker_of(b) for b in range(oracle.B)], time_budget_s, label)
        stats["peak_gb"] = peak_bytes(oracle.device) / 1e9
        if best is None or stats["wall_s"] < best[0]["wall_s"]:
            best = (stats, results, oracle)
    return best


def extrapolate(stats, oracle, truth) -> str:
    """Scale a cut row by the share of the dense chain its walks had resolved when the budget ran out."""
    done = sum(sum(1 for x in chain if x in oracle.known[b]) for b, spans in enumerate(truth) for chain in spans)
    total = sum(len(chain) for spans in truth for chain in spans)
    prog = done / max(1, total)
    if prog > 0.02:
        stats["wall_s"] /= prog
        stats["rounds"] = int(round(stats["rounds"] / prog))
        return "TRUNCATED, extrapolated from %.0f%% of the chain" % (100 * prog)
    return "TRUNCATED, too little progress to extrapolate"


# --------------------------------------------------------------------------- memory
def mask_cap(rows: int, block_size: int, seq_len: int, n_layers: int, budget_bytes: float, hard_cap: int) -> int:
    """Largest anchor count per sample whose final bool attention masks fit in the budget."""

    def nbytes(n):
        q = n * block_size
        return rows * q * (seq_len + q) * n_layers

    lo, hi = 1, hard_cap or (1 << 20)
    if nbytes(1) > budget_bytes:
        return 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if nbytes(mid) <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


def calibrate(oracle, caps: Dict[str, int], reserve_bytes: float, safety: float) -> Dict[str, int]:
    """Bound anchors per forward by measured peak memory, not only by mask bytes.

    Three forwards of increasing size give peak ~= base + slope * X, with
    X = block rows * (S + block rows), the term that attention masks and
    attention itself scale with.  The envelope keeps the steepest measured slope,
    so it errs on the safe side when it is extrapolated.  A cap is then never
    trusted until a real forward of exactly that size has measured it: over
    budget, it is lowered and the gap is bisected; with room to spare, it is
    raised one measured step at a time.  A shape the device rejected (OOM) is
    never tried again, in either key.
    """
    device = oracle.device
    info = free_total_bytes(device)
    if not _accel(device):
        return caps
    if info is None:
        log("mem_get_info unavailable: capping by mask bytes only")
        allowed = float("inf")
    else:
        budget = info[0] + alloc_bytes(device)
        if reserve_bytes > budget // 4:   # a small card: keeping the whole reserve would leave the probe nothing
            log("WARNING: the %s GB reserve is more than a quarter of the %s GB left on this device; using %s GB" % (
                gb(reserve_bytes), gb(budget), gb(budget // 4)))
            reserve_bytes = budget // 4
        allowed = budget - reserve_bytes
    bs, S, rows = oracle.block_size, oracle.S, oracle.B

    def x_of(n, r):
        q = n * bs
        return r * q * (S + q)

    oom: List[Tuple[int, int]] = []   # (rows, X) of forward shapes the device could not run

    def below_oom(n: int, r: int) -> bool:
        """Strictly under a rejected shape in both rows and X (the shape itself does not count)."""
        return all(r * n * bs < ro and x_of(n, r) < xo for ro, xo in oom)

    def ceiling(r: int, top: int) -> int:
        """Largest n <= top whose (rows, X) is under every shape that OOMed; 0 = none is."""
        lo, hi = 0, top
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if below_oom(mid, r):
                lo = mid
            else:
                hi = mid - 1
        return lo

    pts = []
    for n in (8, 32, 128):
        if n > caps["batched"]:
            break
        reset_peak(device)
        try:
            oracle.probe_shape(n)
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc):
                raise
            empty_cache(device)
            oom.append((rows * n * bs, x_of(n, rows)))
            log("the calibration forward OOMed at %d anchors/sample; working from the smaller sizes" % n)
            break
        pts.append((n, peak_bytes(device)))
        log("calibration: %d anchors/sample -> peak %s GB" % (n, gb(pts[-1][1])))
        if pts[-1][1] > allowed:
            break
    slope = 0.0
    for (n0, p0), (n1, p1) in zip(pts, pts[1:]):
        if x_of(n1, rows) > x_of(n0, rows):
            slope = max(slope, (p1 - p0) / (x_of(n1, rows) - x_of(n0, rows)))
    base = max((p - slope * x_of(n, rows) for n, p in pts), default=0.0)

    out = dict(caps)
    for key, r, alone in (("batched", rows, False), ("single", 1, True)):
        # `good` is the largest size that measured within budget, `fail` the smallest that did not
        top, good, fail = caps[key], 0, None
        n = top
        while n > 1 and (base + slope * x_of(n, r)) * safety > allowed:
            n -= 1
        if oom:   # a size the device rejected is the one thing a prediction must not override
            n = min(n, max(1, ceiling(r, top) // 2))
        while True:
            reset_peak(device)
            oracle.max_blocks = n
            try:
                oracle.probe_shape(n, per_sample=alone)
            except Exception as exc:  # noqa: BLE001
                if not is_oom(exc):
                    raise
                empty_cache(device)
                if n <= 1:
                    raise
                oom.append((r * n * bs, x_of(n, r)))
                log("the calibration forward OOMed at %d anchors/sample" % n)
                if good:
                    break   # never retry above a size that OOMed
                n = max(1, n // 2)
                continue
            peak = peak_bytes(device)
            if peak * safety > allowed:
                fail = n
                if n <= 1:
                    log("WARNING: even one anchor per forward measures %s GB, over the %s GB budget" % (
                        gb(peak), gb(allowed / safety)))
                    good = n
                    break
                log("cap %d measured %s GB, over the %s GB budget" % (n, gb(peak), gb(allowed / safety)))
                if good:
                    if fail - 1 <= good:
                        break
                    n = (good + fail) // 2
                    continue
                n = max(1, int(n * max(0.1, allowed / safety / peak)))
                continue
            good = n
            if n >= top or (fail is not None and fail - 1 <= n):
                break
            # room to spare: the next size is predicted from this measurement with the steepest slope
            room = allowed / safety - peak + slope * x_of(n, r)   # largest next n with slope * x <= room
            lo, hi = n, min(top, n * 2, (fail - 1) if fail else top, max(n, ceiling(r, top)))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if slope * x_of(mid, r) <= room:
                    lo = mid
                else:
                    hi = mid - 1
            if lo > n:
                n = lo
                continue
            # The envelope is deliberately steep (it keeps the steepest slope seen), so it can stop
            # well short of what fits.  One 25% step above it is still worth a measurement; a step
            # that measures over budget only narrows the search to the gap it opened.
            step = min(top, (fail - 1) if fail else top, max(n, ceiling(r, top)), max(n + 1, n * 5 // 4))
            if step <= n:
                break
            n = step
        out[key] = max(1, good)
    oracle.max_blocks = 1 << 30
    if info is None:
        log("memory budget unknown; confirmed up to %d anchors/sample batched, %d per-sample" % (
            out["batched"], out["single"]))
    else:
        log("memory: %s GB free, allowed peak %s GB -> up to %d anchors/sample batched, %d per-sample" % (
            gb(info[0]), gb(allowed / safety), out["batched"], out["single"]))
    return out


# --------------------------------------------------------------------------- sweep
FIELDS = [
    "length", "batch", "S", "N", "N_scan", "block_size", "variant", "K", "K_eff", "ctx_kv",
    "rounds", "forwards", "blocks", "rows", "wall_s", "probe_s", "ms_round", "ms_probe",
    "cap", "peak_gb", "chain", "mu", "match", "diff", "mean_step", "step_gap", "coverage", "note",
]


def pad_batch(samples: List[dict], device, random_width: int = 0, dtype=torch.float32):
    """Right-pad a micro-batch the way the streaming collator does (zeros)."""
    lens = [int(s["input_ids"].numel()) for s in samples]
    B, S = len(samples), max(lens)
    ids = torch.zeros(B, S, dtype=torch.long)
    mask = torch.zeros(B, S, dtype=torch.float32)
    for b, s in enumerate(samples):
        ids[b, : lens[b]] = s["input_ids"]
        mask[b, : lens[b]] = s["loss_mask"]
    if random_width:
        hidden = torch.randn(B, S, random_width, dtype=dtype, device=device)
    else:
        hidden = torch.zeros(B, S, samples[0]["hidden"].shape[-1], dtype=samples[0]["hidden"].dtype)
        for b, s in enumerate(samples):
            hidden[b, : lens[b]] = s["hidden"]
        hidden = hidden.to(device)
    return ids.to(device), mask.to(device), hidden, lens


def sweep_config(args, model, length: int, batch: int, samples: List[dict], writer) -> Tuple[List[dict], dict]:
    """Every row of one (length, batch): three dense references, then the K sweep."""
    device = next(model.parameters()).device
    block_size, shift = int(model.block_size), int(model._mining_label_shift())
    draft = model.draft_model
    ids, mask, hidden, lens = pad_batch(
        samples, device, len(draft.target_layer_ids) * int(draft.target_hidden_size) if args.hidden_source == "random" else 0,
        dtype=next(draft.parameters()).dtype)
    B, S = ids.shape
    want = len(draft.target_layer_ids) * int(draft.target_hidden_size)
    if hidden.shape[-1] != want:
        raise SystemExit(
            "hidden states are %d wide but the draft config expects %d (%d taps x %d): check "
            "TARGET_MODEL_PATH, the draft config's target_layer_ids / target_hidden_size, and the "
            "embedding key" % (hidden.shape[-1], want, len(draft.target_layer_ids), int(draft.target_hidden_size)))
    if S > draft.config.max_position_embeddings:
        raise SystemExit("max_length %d exceeds the draft's max_position_embeddings %d" % (
            S, draft.config.max_position_embeddings))
    spans_all = [s["spans"] for s in samples]
    spans = [s["mine"] for s in samples]
    n_sup = [s["n_sup"] for s in samples]
    n_scan = [L - sp[0][0] for L, sp in zip(lens, spans_all)]
    n_mean = sum(n_sup) / B
    n_layers = int(draft.config.num_hidden_layers)
    log("len=%d batch=%d: S=%d, supervised N=%s, mining spans=%s" % (length, B, S, n_sup, [len(x) for x in spans]))

    floor = {"batched": 1 << 30, "single": 1 << 30}   # a forward that OOMs lowers it for the rest of this table

    def oracle_of(per_sample=False, use_ctx=False, max_blocks=1 << 30):
        return MiningOracle(model, ids, hidden, mask, min(max_blocks, floor["single" if per_sample else "batched"]),
                            ctx=ctx if use_ctx else None, per_sample=per_sample, head_blocks=args.head_chunk_blocks)

    def learn(stats, per_sample=False):
        floor["single" if per_sample else "batched"] = min(
            floor["single" if per_sample else "batched"], stats["max_blocks"])

    first = [sp[0][0] for sp in spans]
    ctx = None
    if args.ctx_kv_cache:
        ctx = CtxKVCache(model, ids, hidden, mask, torch.tensor(first, dtype=torch.long, device=device).view(B, 1))
        if ctx.usable:
            log("context K/V cache: %s GB" % gb(ctx.nbytes()))
        else:
            log("this draft has no supported context K/V path; every forward re-projects the context")
            ctx = None
    # warm both forward shapes up before anything is timed
    oracle_of(max_blocks=8).probe_batch([[first[b]] * 8 for b in range(B)])
    oracle_of(per_sample=True, max_blocks=8).probe_batch([[first[b]] * 8 for b in range(B)])
    sync(device)

    budget = args.mask_budget_gb * 1e9
    caps = calibrate(oracle_of(max_blocks=args.max_blocks or (1 << 30)), {
        "batched": mask_cap(B, block_size, S, n_layers, budget, args.max_blocks),
        "single": mask_cap(1, block_size, S, n_layers, budget, args.max_blocks),
    }, args.reserve_gb * 1e9, args.mem_safety)
    chunk_single = min(args.dense_chunk, caps["single"])
    chunk_batch = min(args.dense_chunk, caps["batched"])
    if chunk_single < args.dense_chunk:
        log("NOTE: the shipped dense chunk %d does not fit here; the dense rows use %d" % (args.dense_chunk, chunk_single))
    floor.update(caps)

    rows: List[dict] = []
    ref_steps: List[int] = []

    def emit(variant, klabel, keff, stats, results, oracle, note="", truth=None):
        row = {f: "" for f in FIELDS}
        flat = [sum((list(sp_) for sp_ in (r or [])), []) for r in results]
        steps = [oracle.known[b][p][0] for b, r in enumerate(results) for sp_ in (r or []) for p in sp_]
        if not steps:   # a cut row has no chain: report the anchorable rows it did probe
            steps = [v[0] for b in range(oracle.B) for v in oracle.known[b].values() if v[1]]
        row.update(
            length=length, batch=batch, S=S, N=int(round(n_mean)), N_scan=int(round(sum(n_scan) / B)),
            block_size=block_size, variant=variant, K=klabel, K_eff=round(keff, 1),
            ctx_kv="cache" if getattr(oracle, "ctx", None) is not None else "recompute",
            rounds=stats["rounds"], forwards=stats["forwards"], blocks=stats["blocks"],
            rows=stats["blocks"] * block_size, wall_s=round(stats["wall_s"], 3), probe_s=round(stats["probe_s"], 3),
            ms_round=round(1000.0 * stats["wall_s"] / max(1, stats["rounds"]), 2),
            ms_probe=round(1000.0 * stats["probe_s"] / max(1, stats["blocks"]), 3),
            cap=stats["max_blocks"], peak_gb=round(stats.get("peak_gb", 0.0), 2), note=note,
            chain=round(sum(len(x) for x in flat) / B, 1),
            mean_step=round(sum(steps) / len(steps), 3) if steps else 0.0,
        )
        row["mu"] = round(n_mean / row["chain"], 3) if row["chain"] else 0.0
        if stats.get("truncated"):   # a walk the time budget cut short has no chain to compare
            row.update(chain="", mu="", match="cut", step_gap="")
        if ref_steps and not stats.get("truncated"):
            row["step_gap"] = round(row["mean_step"] - sum(ref_steps) / len(ref_steps), 3)
        if truth is not None and not stats.get("truncated"):
            if variant == "fallback":
                cov = [len(set(a) & set(t)) / max(1, len(t)) for a, t in zip(flat, (sum(x, []) for x in truth))]
                row["coverage"] = round(sum(cov) / B, 4)
                row["match"] = "n/a"
            else:
                diff = sum(len(set(a) ^ set(t)) for a, t in zip(flat, (sum(x, []) for x in truth)))
                row["diff"] = diff
                row["match"] = "exact" if diff == 0 else "diff"
        rows.append(row)
        writer(row)
        return row

    # 1) today's miner: one forward per sample per chunk
    stats, results, orc = timed(
        lambda: oracle_of(per_sample=True, max_blocks=max(1, chunk_single)),
        lambda b: walk_dense(spans[b], lens[b], shift, chunk_single), 0.0, "dense shipped", args.repeat)
    emit("dense-shipped", "N", sum(n_scan) / B, stats, results, orc,
         note="today's miner: per-sample forwards, chunk %d" % chunk_single)
    learn(stats, True)
    shipped = results

    # 2) batched dense: the reference every other row is checked against
    stats, results, orc = timed(
        lambda: oracle_of(max_blocks=max(1, chunk_batch)),
        lambda b: walk_dense(spans[b], lens[b], shift, chunk_batch), 0.0, "dense batched", args.repeat)
    learn(stats)
    ref_steps = [orc.known[b][p][0] for b, t in enumerate(results) for sp_ in t for p in sp_]
    moved = sum(len(set(sum(a, [])) ^ set(sum(t, []))) for a, t in zip(results, shipped))
    emit("dense-batched", "N", sum(n_scan) / B, stats, results, orc, truth=shipped,
         note="reference" + ("" if not moved else "; per-sample forwards move %d anchors" % moved))
    truth = results

    # 3) batched dense with the context K/V cache: is the cache exact on this hardware?
    if ctx is not None:
        stats, results, orc = timed(
            lambda: oracle_of(use_ctx=True, max_blocks=max(1, chunk_batch)),
            lambda b: walk_dense(spans[b], lens[b], shift, chunk_batch), 0.0, "dense cached", args.repeat)
        row = emit("dense-cached", "N", sum(n_scan) / B, stats, results, orc, truth=truth)
        learn(stats)
        if row["match"] != "exact":
            log("WARNING: cached and uncached forwards disagree here (%s); the cache is OFF for the sweep" % row["match"])
            ctx = None
    use_cache = ctx is not None

    # 4) the sweep
    plans = []
    for b in range(B):
        per = {}
        for label, mode, value in parse_ks(args.k_values, n_sup[b]):
            segs = plan_segments(spans[b], mode, value)
            # more walks than positions is the dense scan; that sample simply falls back to it
            if segs and len(segs) < n_scan[b]:
                per[label] = (segs, value if mode == "count" else 0)
        plans.append(per)
    labels = list(dict.fromkeys(label for per in plans for label in per))
    for label in labels:
        hits = [per.get(label) for per in plans]
        for variant in args.variants:
            make = walk_exact if variant == "precise" else walk_pool

            def walker_of(b):
                if hits[b]:
                    return make(spans[b], hits[b][0], shift, hits[b][1])
                return walk_dense(spans[b], lens[b], shift, caps["batched"])

            oracle = oracle_of(use_ctx=use_cache, max_blocks=caps["batched"])
            reset_peak(device)
            stats, results = drive(oracle, [walker_of(b) for b in range(B)], args.time_budget,
                                   "%s K=%s" % (variant, label))
            stats["peak_gb"] = peak_bytes(device) / 1e9
            learn(stats)
            note = ""
            if stats["truncated"]:
                note = extrapolate(stats, oracle, truth)
                if label == "1":   # one walk per sample, so the rounds are the chain itself
                    stats["rounds"] = max(sum(len(c) for c in t) for t in truth)
                    note += "; rounds taken from the dense chain"
            elif args.ctx_kv_cache and not use_cache:
                note = "context K/V cache off"
            emit(variant, label, sum(max(1, h[1] or len(h[0])) for h in hits if h) / B, stats, results, oracle,
                 note=note, truth=truth)
            del oracle
            gc.collect()
            empty_cache(device)
    return rows, {"truth": truth, "caps": caps, "cache_ok": use_cache, "ctx_cache": ctx}


# --------------------------------------------------------------------------- summary + output
def _fmt(r: dict, base: float) -> str:
    tail = "  coverage=%s" % r["coverage"] if r["variant"] == "fallback" and r["coverage"] != "" else ""
    return "   %-8s K=%-5s %9.3fs  rounds=%-6s forwards=%-5s %5.2fx  %s%s%s" % (
        r["variant"], r["K"], r["wall_s"], r["rounds"], r["forwards"], base / r["wall_s"] if r["wall_s"] else 0.0,
        r["match"], tail, "  [" + r["note"] + "]" if r["note"] else "")


def _regime(mu: float) -> str:
    if mu >= 3.0:
        return "mu >= 3: the search is worth it, about a third of dense's probes or fewer"
    if mu >= 1.6:
        return "mu 1.6-3: marginal, let the timings decide"
    return "mu < 1.6: dense is already near the probe floor; the search cannot save much"


def describe(args) -> List[str]:
    """The settings the rows can only be read with."""
    hidden = args.hidden_states or ("random" if args.hidden_source == "random" else "captured here")
    return [
        "mined-anchor K probe, %s" % time.strftime("%Y-%m-%d %H:%M"),
        "dataset=%s  pick=%s  scan=%d  min_supervised=%d" % (
            args.dataset, args.pick, args.scan_records, args.min_supervised),
        "target=%s  backend=%s  tp=%d  hidden=%s" % (
            args.target_model, args.target_backend, args.target_tp, hidden),
        "draft=%s  config=%s%s" % (
            args.draft_model or "random weights (timing only)", args.draft_config or "the checkpoint's",
            "  recipe=%s" % args.recipe if args.recipe else ""),
        "dtype=%s  template=%s  lengths=%s  batches=%s" % (
            args.torch_dtype, args.chat_template, args.lengths, args.batches),
        "K=%s  variants=%s  time_budget_s=%s  repeat=%d  ctx_kv=%s" % (
            args.k_values, args.variants, args.time_budget, args.repeat, args.ctx_kv_cache),
        "mask_budget_gb=%s  reserve_gb=%s  mem_safety=%s  max_blocks=%s  dense_chunk=%d  head_chunk_blocks=%d" % (
            args.mask_budget_gb, args.reserve_gb, args.mem_safety, args.max_blocks, args.dense_chunk,
            args.head_chunk_blocks),
        "",
    ]


def summarise(rows: List[dict]) -> List[str]:
    out: List[str] = []
    groups: Dict[Tuple[int, int], List[dict]] = {}
    for row in rows:
        groups.setdefault((row["length"], row["batch"]), []).append(row)
    for (length, batch), table in groups.items():
        ref = next((r for r in table if r["variant"] == "dense-batched"), None)
        shipped = next((r for r in table if r["variant"] == "dense-shipped"), None)
        if ref is None:
            continue
        base = (shipped or ref)["wall_s"]
        m = max(1.0, ref["chain"] * batch)
        out.append("== max_length=%d batch=%d: S=%d supervised=%d chain=%s mu=%s  (%s) ==" % (
            length, batch, ref["S"], ref["N"], ref["chain"], ref["mu"], _regime(ref["mu"])))
        for r in table:
            if r["variant"].startswith("dense"):
                out.append("   %-13s %9.3fs  forwards=%-5s peak=%6s GB  %s%s" % (
                    r["variant"], r["wall_s"], r["forwards"], r["peak_gb"], r["match"],
                    "  [" + r["note"] + "]" if r["note"] else ""))
        out.append("   %-6s | %-31s | %s" % (
            "K", "precise: rounds probes/m    wall vs dense", "fallback: rounds probes/m    wall vs dense"))
        for label in dict.fromkeys(r["K"] for r in table if not r["variant"].startswith("dense")):
            cells = []
            for variant in ("precise", "fallback"):
                r = next((x for x in table if x["variant"] == variant and x["K"] == label), None)
                if r is None:
                    cells.append("-")
                    continue
                cut = "*" if str(r["note"]).startswith("TRUNCATED") else ""
                cell = "%6s %6.2f %8.3fs %5.2fx%s" % (
                    r["rounds"], r["blocks"] / m if r["blocks"] else 0.0, r["wall_s"],
                    base / r["wall_s"] if r["wall_s"] else 0.0, cut)
                cells.append(cell + ("  cov=%s" % r["coverage"] if variant == "fallback" and r["coverage"] != "" else ""))
            out.append("   %-6s | %-31s | %s" % (label, cells[0], cells[1]))
        out.append("   vs dense = speed-up over today's miner;  * = cut by the time budget and extrapolated")
        for variant in ("precise", "fallback"):
            cand = [r for r in table if r["variant"] == variant]
            if not cand:
                continue
            solid = [r for r in cand if not str(r["note"]).startswith("TRUNCATED")] or cand
            out.append(_fmt(min(solid, key=lambda r: r["wall_s"]), base).replace("K=", "BEST K=", 1))
        out.append("")
    if not out:
        out.append("no rows were produced")
    return out


class TableWriter:
    def __init__(self, out_dir: str):
        self.dir = os.path.join(out_dir, time.strftime("run-%Y%m%d-%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.csv_path, self.json_path, self.md_path = (os.path.join(self.dir, n) for n in
                                                       ("results.csv", "results.json", "results.md"))
        self.rows: List[dict] = []
        self.fh = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.fh, fieldnames=FIELDS)
        self.w.writeheader()

    def __call__(self, row: dict) -> None:
        self.rows.append(row)
        self.w.writerow(row)
        self.fh.flush()
        with open(self.json_path, "w", encoding="utf-8") as fh:
            json.dump(self.rows, fh, indent=1)
        log("  %-13s K=%-5s rounds=%-6s fwd=%-5s wall=%-8s peak=%-6s %s %s" % (
            row["variant"], row["K"], row["rounds"], row["forwards"], row["wall_s"],
            row["peak_gb"], row["match"], row["note"]))

    def close(self, summary: List[str]) -> None:
        self.fh.close()
        with open(self.md_path, "w", encoding="utf-8") as fh:
            fh.write("# mined-anchor K probe\n\n")
            fh.write("| " + " | ".join(FIELDS) + " |\n|" + "|".join(["---"] * len(FIELDS)) + "|\n")
            for row in self.rows:
                fh.write("| " + " | ".join(str(row.get(f, "")) for f in FIELDS) + " |\n")
        with open(os.path.join(self.dir, "report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(summary) + "\n")
        log("table: %s" % self.csv_path)
        log("summary: %s" % os.path.join(self.dir, "report.txt"))


# --------------------------------------------------------------------------- stages
def draft_device_index(args) -> int:
    """Index into the visible devices; the orchestrator narrows visibility to one card and passes 0."""
    return int(args.draft_npu) if args.draft_npu else 0


def run_draft_stage(args) -> int:
    batches = {}
    for length in args.lengths:
        for batch in args.batches:
            if args.hidden_states:
                batches[(length, batch)] = samples_from_offline_dir(args, length, batch)
            elif args.hidden_source == "random":
                batches[(length, batch)] = select_samples(args, load_tokenizer(args), length, batch)
            else:
                samples = load_cache(args, length, batch)
                if samples is None:
                    others = sorted(glob.glob(os.path.join(
                        args.out_dir, "cache", "*", "len%d_bs%d.pt" % (length, batch))))
                    raise SystemExit(
                        "no hidden states for len=%d bs=%d. Run without --stage first, or point "
                        "--hidden-states at prepared features.%s" % (length, batch, (
                            "\nA cache for this (length, batch) does exist under other settings: %s\nDataset, target, "
                            "target backend, tap offset and sample selection select the cache; pass the same values "
                            "as when it was captured." % ", ".join(others) if others else "")))
                batches[(length, batch)] = samples
    model, draft, _ = build_model(build_cfg(args, max(args.lengths), max(args.batches)),
                                  draft_device_index(args), args.allow_random_draft)
    device = next(model.parameters()).device
    info = free_total_bytes(device)
    if info:
        log("draft on %s: %s GB free of %s GB" % (device, gb(info[0]), gb(info[1])))
    log("draft ready: block_size=%d layers=%d taps=%d tap_width=%d label_shift=%d strategy=%s" % (
        model.block_size, draft.config.num_hidden_layers, len(draft.target_layer_ids),
        int(draft.target_hidden_size), model._mining_label_shift(), type(model).__name__))
    if args.hidden_source == "random":
        log("random hidden states: timing only, acceptance is meaningless")
    writer = TableWriter(args.out_dir)
    try:
        for (length, batch), samples in batches.items():
            if not samples:
                log("no eligible samples for len=%d bs=%d; skipped" % (length, batch))
                continue
            try:
                sweep_config(args, model, length, batch, samples, writer)
            except Exception as exc:  # noqa: BLE001 - one bad config must not cost the others
                if not is_oom(exc):
                    raise
                log("OOM at len=%d batch=%d (%s); skipped" % (length, batch, str(exc)[:160]))
            finally:
                gc.collect()
                empty_cache(device)
    finally:
        summary = describe(args) + summarise(writer.rows)
        print("\n===== summary =====\n" + "\n".join(summary), flush=True)
        writer.close(summary)
    return 0


# --------------------------------------------------------------------------- self-test
def _tiny_draft_config() -> dict:
    return {
        "architectures": ["DominoDraftModel"], "attention_bias": False, "attention_dropout": 0.0,
        "block_size": 4, "bos_token_id": 0,
        "dflash_config": {
            "mask_token_id": 1, "target_layer_ids": [0, 1], "projector_type": "domino",
            "fusion_mode": "flare", "heterogeneous_kv": True, "pure_draft_prefix_len": 0,
            "emb_dim": 16, "gru_hidden_dim": 32, "shift_label": True, "use_hidden_proj": False,
            "hidden_proj_dim": 16, "channel_balanced": False, "out_proj_after_norm": True,
            "target_hidden_size": 64, "sliding_window": [8, 8], "qat_w_bit": 4, "qat_a_bit": 8,
            "qat_exclude": ["embed_proj"],
        },
        "dtype": "float32", "eos_token_id": 0, "head_dim": 16, "hidden_act": "silu", "hidden_size": 32,
        "intermediate_size": 64, "layer_types": ["sliding_attention", "sliding_attention"],
        "max_position_embeddings": 4096, "max_window_layers": 2, "model_type": "qwen3",
        "num_attention_heads": 2, "num_hidden_layers": 2, "num_key_value_heads": 1, "num_target_layers": 2,
        "pad_token_id": 0, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 10000.0,
        "sliding_window": None, "tie_word_embeddings": False, "use_cache": True, "use_sliding_window": True,
        "vocab_size": 512,
    }


def _selftest_algo() -> bool:
    """Walkers against the production chain walk, on synthetic stop tables."""
    import numpy as np

    from specforge.algorithms.common.dflash_family_model import walk_anchor_chain

    rng = np.random.default_rng(0)
    cases, bad = 0, []
    layouts = {"single": [(40, 560)], "multi": [(40, 300), (360, 800), (900, 1460)]}
    for bs, shift in ((16, 0), (16, 1), (8, 1), (4, 0)):
        for name, p_full, p_cont in (("mu~1", 0.0, 0.93), ("mu~3", 0.05, 0.55), ("mu~6", 0.22, 0.35)):
            for layout, spans in layouts.items():
                S = 1500
                stop = np.ones((S, bs), dtype=bool)
                anch = np.zeros(S, dtype=bool)
                for a, b in spans:
                    for x in range(a, b - 1):
                        anch[x] = True
                        if rng.random() >= p_full:
                            k = 0
                            while k < bs - 1 and rng.random() < p_cont:
                                k += 1
                            stop[x, :k] = False
                stop[:, : 1 - shift] = False   # slots below the first proposal never stop
                truth = []
                for a, b in spans:
                    chain, _, _ = walk_anchor_chain(
                        torch.from_numpy(stop.copy()), torch.from_numpy(anch), a, 0, shift, limit=b - 1)
                    truth.append([int(v) for v in chain])
                n = sum(b - a for a, b in spans)
                orc = TableOracle([stop], [anch], shift, bs, max_blocks=64)
                _, res = drive(orc, [walk_dense(spans, S, shift, 333)], 0.0, "selftest")
                cases += 1
                if res[0] != truth:
                    bad.append("dense %s" % name)
                for label, mode, value in parse_ks(["N/24", "N/8", "8", "1"], n):
                    segs = plan_segments(spans, mode, value)
                    lanes = value if mode == "count" else 0
                    orc = TableOracle([stop], [anch], shift, bs, max_blocks=37)
                    _, res = drive(orc, [walk_exact(spans, segs, shift, lanes)], 0.0, "selftest")
                    cases += 1
                    if res[0] != truth:
                        bad.append("precise %s bs=%d shift=%d %s K=%s" % (name, bs, shift, layout, label))
                    if label == "1":   # one walk: a round per anchor of the whole sample
                        want = sum(len(c) for c in truth)
                        cases += 1
                        if res[0] == truth and orc.forwards != want:
                            bad.append("sequential %s bs=%d shift=%d %s: %d rounds for %d anchors" % (
                                name, bs, shift, layout, orc.forwards, want))
                    orc = TableOracle([stop], [anch], shift, bs, max_blocks=37)
                    _, res = drive(orc, [walk_pool(spans, segs, shift, lanes)], 0.0, "selftest")
                    # a pool node is any anchorable position a segment walk visited, minus the first of each walk
                    pool = sum(res[0], [])
                    probed = list(orc.known[0])
                    walks = sum(1 for _p, lo, _hi in segs if anch[lo])
                    cases += 1
                    if (not all(anch[p] for p in pool)
                            or len(pool) != sum(1 for p in probed if anch[p]) - walks):
                        bad.append("fallback %s bs=%d shift=%d %s K=%s" % (name, bs, shift, layout, label))
    print("algo: %d checks on synthetic tables (single- and multi-span, shift 0/1): %s" % (
        cases, "ok" if not bad else "%d FAILED, first: %s" % (len(bad), bad[:3])))
    return not bad


def _selftest_model(args) -> bool:
    """A tiny real draft through the training assembly path, mining responses built to agree with it."""
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="probe_selftest_")
    try:
        return _selftest_model_in(tmp, args)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _selftest_model_in(tmp, args) -> bool:
    import numpy as np
    from safetensors.torch import save_file

    from specforge.config import Config

    draft_json, target_dir = os.path.join(tmp, "draft.json"), os.path.join(tmp, "target")
    os.makedirs(target_dir)
    with open(draft_json, "w") as fh:
        json.dump(_tiny_draft_config(), fh)
    with open(os.path.join(target_dir, "config.json"), "w") as fh:
        json.dump({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 64,
            "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 2, "vocab_size": 512, "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "tie_word_embeddings": False,
            "torch_dtype": "float32",
        }, fh)
    gen = torch.Generator().manual_seed(0)
    save_file({
        "model.embed_tokens.weight": torch.randn(512, 64, generator=gen) * 0.02,
        "lm_head.weight": torch.randn(512, 64, generator=gen) * 0.02,
    }, os.path.join(target_dir, "model.safetensors"))
    model, draft, _ = build_model(Config.model_validate({
        "model": {"target_model_path": target_dir, "draft_model_config": draft_json, "trust_remote_code": False,
                  "torch_dtype": "float32", "embedding_key": "model.embed_tokens.weight",
                  "lm_head_key": "lm_head.weight", "mask_token_id": 1},
        "data": {"hidden_states_path": os.path.join(tmp, "unused"), "max_length": 512},
        "training": {"strategy": "domino", "attention_backend": "sdpa", "anchor_policy": "mined",
                     "anchor_mining_chunk_candidates": 64, "anchor_mining_head_chunk_blocks": 64},
    }), 0, allow_random=True)

    bs, shift, vocab = int(model.block_size), int(model._mining_label_shift()), int(draft.config.vocab_size)
    rng = np.random.default_rng(7)
    layouts = [(48, 330, 2), (40, 260, 3)]   # (first supervised, end, number of supervised spans)
    B, S = len(layouts), max(e for _, e, _ in layouts)
    width = len(draft.target_layer_ids) * int(draft.target_hidden_size)
    dev = next(model.parameters()).device
    ids = torch.randint(0, vocab, (B, S), generator=gen).to(dev)
    hidden = torch.randn(B, S, width, generator=gen).to(dev)
    mask = torch.zeros(B, S, device=dev)
    samples, expect = [], []
    for b, (s0, s1, n_spans) in enumerate(layouts):
        width_span = (s1 - s0 - 6 * (n_spans - 1)) // n_spans
        spans = [(s0 + k * (width_span + 6), s0 + k * (width_span + 6) + width_span) for k in range(n_spans)]
        for a, e in spans:
            mask[b, a:e] = 1.0
        oracle = MiningOracle(model, ids[b : b + 1], hidden[b : b + 1], mask[b : b + 1], 1 << 30)
        chains = []
        for a, e in spans:
            chain, c = [], a
            while c + shift + bs < e:
                chain.append(c)
                full = rng.random() < 0.12
                run = 0
                while run < bs - 1 and rng.random() < 0.55:
                    run += 1
                for k in range(bs):
                    props = oracle.proposals(0, c)
                    if full or k < run:
                        ids[b, c + shift + k] = props[k]
                    else:
                        ids[b, c + shift + k] = int((props[k] + 1 + rng.integers(0, vocab - 1)) % vocab)
                        break
                c += (bs if full else run) + shift
            # The tail was never built, so the span ends at the next anchor.  That anchor's
            # token stays supervised (it is the label of the chain's last block), the rest does not.
            mask[b, c + 1 : e] = 0.0
            chains.append(chain)
        samples.append(make_sample(b, ids[b], mask[b]))
        samples[-1]["hidden"] = hidden[b]
        expect.append(chains)
    print("model: %d samples on %s, %d supervised spans, expected chains %s, mu=%s" % (
        B, dev, sum(len(c) for c in expect), [[len(x) for x in c] for c in expect],
        [round(s["n_sup"] / sum(len(x) for x in c), 2) for s, c in zip(samples, expect)]))

    local = argparse.Namespace(**vars(args))
    local.hidden_source, local.max_blocks, local.mask_budget_gb = "cache", 23, 0.002
    local.repeat, local.time_budget, local.reserve_gb, local.mem_safety = 1, 0.0, 0.0, 1.0
    local.k_values, local.variants = ["N/4", "16", "3", "1"], ["precise", "fallback"]
    rows: List[dict] = []
    rows, ref = sweep_config(local, model, S, B, samples, rows.append)
    print("  %-13s %-5s %-6s %-5s %-8s %-6s %-6s %s" % ("variant", "K", "rounds", "fwd", "wall_s", "match", "cov", "note"))
    for r in rows:
        print("  %-13s %-5s %-6s %-5s %-8.3f %-6s %-6s %s" % (
            r["variant"], r["K"], r["rounds"], r["forwards"], r["wall_s"], r["match"], r["coverage"], r["note"]))
    bad = []
    if ref["truth"] != expect:
        bad.append("the dense chain differs from the constructed one")
    for r in rows:
        if r["variant"] in ("precise", "dense-batched", "dense-cached") and r["match"] != "exact":
            bad.append("%s K=%s is %s" % (r["variant"], r["K"], r["match"]))
    if not ref["cache_ok"]:
        bad.append("the context K/V cache is not usable or not exact")
    split = [r for r in rows if r["forwards"] > r["rounds"] * len(samples)]
    print("model: %d rows, %d of them split a round over several forwards; %s" % (
        len(rows), len(split), "ok" if not bad else "FAILED: " + "; ".join(bad)))
    return not bad


def run_selftest(args) -> int:
    ok = _selftest_algo() and _selftest_model(args)
    print("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# --------------------------------------------------------------------------- main
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "target", "draft"], default="all")
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--target-model", default=TARGET_MODEL_PATH)
    ap.add_argument("--draft-config", default=DRAFT_CONFIG)
    ap.add_argument("--draft-model", default=DRAFT_MODEL_PATH,
                    help="draft checkpoint: HF directory, SpecForge run directory, or training_state.pt")
    ap.add_argument("--recipe", default=RECIPE, help="training recipe whose model/training settings are reused")
    ap.add_argument("--strategy", default=STRATEGY, help="training.strategy; a recipe's value wins")
    ap.add_argument("--chat-template", default=CHAT_TEMPLATE)
    ap.add_argument("--embedding-key", default=EMBEDDING_KEY)
    ap.add_argument("--lm-head-key", default=LM_HEAD_KEY)
    ap.add_argument("--lengths", default=",".join(str(v) for v in MAX_TRAIN_LENGTHS))
    ap.add_argument("--batches", default=",".join(str(v) for v in TRAIN_BATCH_SIZES))
    ap.add_argument("--scan-records", type=int, default=SCAN_RECORDS)
    ap.add_argument("--min-supervised", type=int, default=MIN_SUPERVISED_TOKENS)
    ap.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default=TORCH_DTYPE)
    ap.add_argument("--pick", choices=["longest", "first"], default=PICK_MODE)
    ap.add_argument("--train-only-last-turn", action="store_true", default=False)
    ap.add_argument("--k-values", default=",".join(K_SWEEP))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--target-tp", type=int, default=TARGET_TP_SIZE)
    ap.add_argument("--npu-ids", default=",".join(str(v) for v in TARGET_NPU_IDS) if TARGET_NPU_IDS else "",
                    help="physical cards for the target stage; '' = leave the shell's visibility alone")
    ap.add_argument("--draft-npu", default="" if DRAFT_NPU_ID is None else str(DRAFT_NPU_ID),
                    help="physical card for the draft stage; the orchestrator passes 0 itself")
    ap.add_argument("--target-backend", choices=["sglang", "hf"], default=TARGET_BACKEND)
    ap.add_argument("--target-load", choices=["tp", "auto"], default="tp", help="hf backend only")
    ap.add_argument("--target-mem-fraction", type=float, default=TARGET_MEM_FRACTION)
    ap.add_argument("--target-attn-backend", default=TARGET_ATTN_BACKEND)
    ap.add_argument("--tap-offset", type=int, default=0,
                    help="hf backend: 0 taps each layer's output (SGLang's convention), 1 its input")
    ap.add_argument("--hidden-states", default=HIDDEN_STATES_PATH,
                    help="prepared features: a specforge_hidden_states_v1 directory")
    ap.add_argument("--hidden-source", choices=["cache", "random"], default="cache")
    ap.add_argument("--allow-random-draft", action="store_true")
    ap.add_argument("--dense-chunk", type=int, default=DENSE_CHUNK_CANDIDATES)
    ap.add_argument("--head-chunk-blocks", type=int, default=HEAD_CHUNK_BLOCKS)
    ap.add_argument("--ctx-kv-cache", action=argparse.BooleanOptionalAction, default=CTX_KV_CACHE)
    ap.add_argument("--mask-budget-gb", type=float, default=MASK_BUDGET_GB)
    ap.add_argument("--reserve-gb", type=float, default=RESERVE_GB)
    ap.add_argument("--mem-safety", type=float, default=MEM_SAFETY)
    ap.add_argument("--max-blocks", type=int, default=MAX_BLOCKS_PER_FORWARD)
    ap.add_argument("--time-budget", type=float, default=TIME_BUDGET_S)
    ap.add_argument("--repeat", type=int, default=REPEAT)
    ap.add_argument("--torchrun-port", type=int, default=TORCHRUN_PORT)
    ap.add_argument("--dist-timeout", type=int, default=DIST_TIMEOUT_MIN)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    args.lengths = sorted({int(v) for v in str(args.lengths).split(",") if v.strip()})
    args.batches = sorted({int(v) for v in str(args.batches).split(",") if v.strip()})
    args.k_values = [v for v in str(args.k_values).split(",") if v.strip()]
    args.variants = [v for v in str(args.variants).split(",") if v.strip()]
    ids = str(args.npu_ids).strip()
    args.npu_ids = [int(v) for v in ids.split(",") if v.strip()] if ids else []
    if not args.lengths or not args.batches:
        ap.error("--lengths and --batches must each name at least one value")
    bad = [v for v in args.variants if v not in ("precise", "fallback")]
    if bad:
        ap.error("unknown variant(s) %s: use precise, fallback" % ",".join(bad))
    try:
        parse_ks(args.k_values, 1000)   # syntax only; a bad token must not wait for the model to load
    except SystemExit as exc:
        ap.error(str(exc))
    return args


def main(argv=None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.selftest:
        return run_selftest(args)
    if args.stage == "target":
        return run_target_stage(args)
    if args.stage == "draft":
        return run_draft_stage(args)
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.hidden_states and args.hidden_source == "cache":
        todo = [(l, b) for l in args.lengths for b in args.batches if load_cache(args, l, b) is None]
        if todo:
            log("hidden states to capture: %s" % ", ".join("len%d/bs%d" % t for t in todo))
            rc = launch_stage(args, "target", cards=args.npu_ids, torchrun=args.target_tp > 1)
            if rc != 0:
                log("target stage failed with code %d" % rc)
                return rc
        else:
            log("every hidden-state cache is present; skipping the target stage")
    # the draft never needs more than one card: the first target card unless DRAFT_NPU_ID says otherwise
    card = int(args.draft_npu) if args.draft_npu else (args.npu_ids[0] if args.npu_ids else None)
    return launch_stage(args, "draft", cards=[card] if card is not None else None,
                        extra=["--draft-npu", "0"] if card is not None else ())


if __name__ == "__main__":
    sys.exit(main())
