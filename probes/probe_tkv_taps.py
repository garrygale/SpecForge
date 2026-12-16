#!/usr/bin/env python3
"""Probe: do the taps SGLang captures for a tkv draft rebuild the target's real cache?

tkv training feeds the draft K/V rebuilt from captured taps; serving will hand
it the K/V the target wrote into its cache.  The two only agree when capture id
``L - 1`` is the residual stream entering layer ``L``.  This probe takes one
prompt's captured taps, rebuilds the paired layers' K/V with the frozen
projections (the evaluator's training-path source), and compares them with the
K/V an HF copy of the same target writes for the same tokens.  Exit code 0 only
when every paired layer agrees within TOLERANCE.

Run from the repo root, in the SpecForge training environment, against a capture
server started for the draft's config.  The HF copy of the 35B does not fit
next to the server, so the usual run is in two steps: capture while the server
is up, analyse once it is down.
  python probes/probe_tkv_taps.py --server-url http://127.0.0.1:30000 \\
      --target-model-path Qwen/Qwen3.6-35B-A3B \\
      --draft-model-config configs/qwen3.6-35b-a3b-miniDraft-tkv.json \\
      --save-taps taps.pt
  python probes/probe_tkv_taps.py --load-taps taps.pt \\
      --target-model-path Qwen/Qwen3.6-35B-A3B \\
      --draft-model-config configs/qwen3.6-35b-a3b-miniDraft-tkv.json \\
      --target-devices npu:0,npu:1,npu:2,npu:3
Both fit at once for a small target: --server-url alone does the two steps in
one go.

The feature is read back the way a run's consumer reads it: the run's own
Mooncake store, set up through its environment (MOONCAKE_METADATA_SERVER,
MOONCAKE_MASTER_SERVER_ADDR, and the rest as for a training run).  The server
is launched with --spec-capture-aux-layer-ids equal to the draft's
target_layer_ids, as for the training run.

A target quantized by msModelSlim (a quant_model_description.json) is loaded
as quantized.  Its K/V projections then run the engines' matmul, and on the
NPU each is first checked against its fp64 replay.

The prompt is text from the target's own tokenizer (a built-in paragraph,
--prompt or --prompt-file), cut to --prompt-tokens; --random-prompt sends
random token ids instead.  The verdict is in three parts.  "tap ids" asks
which of the HF copy's layer inputs, two around its own included, each
server tap is nearest: that answers the capture point even when the two
implementations drift apart numerically.  "own input under noise" is the HF
copy's own instability on that prompt, the cosine between its taps and the
same taps with noise of 0.1% and 1% of its rms on every layer's output; a
server cosine below it is the implementations differing, not the capture.  A
line above the table repeats the server cosine by position, every layer:
drift that grows along the sequence shows there, not in the per-layer rows.

Without a server, the same analysis runs on the HF copy alone: the target's own
layer input has to pass and the same taps one layer early have to fail.
  python probes/probe_tkv_taps.py --selftest --target-model-path ... \\
      --draft-model-config ... [--target-devices ...]
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PROBE = "tkv-tap-probe"
# Largest |difference| over the largest reference value.  bf16 rounding inside
# one implementation measured up to 3% (K) on Qwen3.5-0.8B; a one-layer error
# landed 9-48% away, so a capture also has to sit nearer than half of that.
TOLERANCE = 0.10
# Noise on every layer's output, as a fraction of its rms.
NOISE = (0.001, 0.01)
# Each server tap is looked for this far around its own layer's input.
NEARBY = (-2, -1, 1, 2)
PROMPT = (
    "The train left the station at six in the morning. Outside the window, "
    "fields gave way to hills, and a thin mist hung over the river. She opened "
    "the letter again and read it twice. Nothing in it had changed, yet it "
    "seemed to say something new each time. By noon the carriage was half "
    "empty, and the conductor had stopped checking tickets. She folded the "
    "letter, put it back in her coat, and watched the hills roll past until "
    "she fell asleep."
)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server-url", help="the running capture server")
    parser.add_argument("--target-model-path")
    parser.add_argument(
        "--draft-model-config", help="a tkv draft config: it names the tap layers"
    )
    parser.add_argument(
        "--target-devices",
        help="comma-separated devices the HF copy of the target is spread over "
        "(default: the NPU, else the CPU)",
    )
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--random-prompt", action="store_true", help="random token ids, no text"
    )
    parser.add_argument("--prompt", help="prompt text instead of the built-in one")
    parser.add_argument("--prompt-file", help="read the prompt text from here")
    parser.add_argument(
        "--tokenizer", help="where the tokenizer lives (default: the target path)"
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="no server: the analysis on the HF copy alone",
    )
    parser.add_argument(
        "--save-taps",
        help="with --server-url: capture only and keep the taps here, "
        "for --load-taps once the server is down",
    )
    parser.add_argument(
        "--load-taps",
        help="analyse the taps kept by --save-taps (their tokens come along)",
    )
    args = parser.parse_args(argv)
    if args.save_taps and (not args.server_url or args.selftest or args.load_taps):
        parser.error("--save-taps goes with --server-url alone")
    if args.load_taps and (args.server_url or args.selftest):
        parser.error(
            "--load-taps analyses a saved capture: drop --server-url and --selftest"
        )
    if args.prompt and args.prompt_file:
        parser.error("--prompt and --prompt-file say the same thing twice")
    return args


def _capture(server_url, target_model_path, draft_config_path, tokens, timeout):
    """One capture from the running server: its taps ``[n, L, H]`` and their ids."""
    from specforge.algorithms.builtin import builtin_algorithm_registry
    from specforge.config import Config
    from specforge.inference.adapters.server_capture import (
        SGLangServerCaptureAdapter,
        ServerCaptureFailure,
        ServerCaptureSchema,
    )
    from specforge.inference.capture import CaptureConfig
    from specforge.runtime.contracts import PromptTask
    from specforge.training.capture_contract import (
        resolve_server_capture_contract,
        resolve_streaming_capture,
    )
    from specforge.training.disaggregated import _mooncake_store
    from specforge.training.model_loading import resolve_draft_config

    algorithm = builtin_algorithm_registry().resolve("domino")
    config = Config.model_validate(
        {
            "model": {
                "target_model_path": target_model_path,
                "draft_model_config": draft_config_path,
                "target_backend": "sglang",
            },
            "data": {"train_data_path": "probe.jsonl"},
            "training": {
                "strategy": "domino",
                "max_steps": 1,
                "batch_size": 1,
                "accumulation_steps": 1,
            },
            "run_id": PROBE,
            "deployment": {
                "mode": "disaggregated",
                "disaggregated": {
                    "control_dir": PROBE,
                    "backend": "mooncake",
                    "server_urls": [server_url],
                },
            },
        }
    )
    contract = resolve_server_capture_contract(config, algorithm=algorithm)
    draft_config = resolve_draft_config(
        config, provider=algorithm.providers.model.draft_config
    )
    request = resolve_streaming_capture(
        config, algorithm=algorithm, draft_config=draft_config
    )
    layout = request.layout
    capture = CaptureConfig.from_strategy(
        required_features=request.required_features,
        aux_hidden_state_layer_ids=contract.aux_layer_ids,
        target_repr=algorithm.providers.server_streaming_for(
            config.model.input_modality
        ).target_representation,
        target_hidden_size=contract.target_hidden_size,
        target_vocab_size=contract.target_vocab_size,
        draft_vocab_size=contract.draft_vocab_size,
    )
    store = _mooncake_store(config)
    adapter = SGLangServerCaptureAdapter(
        server_url,
        store,
        run_id=config.run_id,
        algorithm="domino",
        schema=ServerCaptureSchema(
            aux_feature=layout.aux_feature,
            last_hidden_feature=layout.last_hidden_feature,
            passthrough=layout.passthrough,
            attention_mask_feature=layout.attention_mask_feature,
        ),
        timeout_s=timeout,
    )
    task = PromptTask(
        run_id=config.run_id,
        task_id=PROBE,
        source_id=PROBE,
        payload={"input_ids": tokens, "loss_mask": [1] * len(tokens)},
        max_length=len(tokens),
        metadata={"num_tokens": len(tokens)},
    )
    ref = adapter.produce_refs([task], capture=capture)[0]
    if isinstance(ref, ServerCaptureFailure):
        raise RuntimeError(f"the client rejected the capture: {ref.reason}")
    # The server publishes the taps concatenated along the feature dim:
    # [1, n, L * H], layer by layer in the order of the aux ids.
    tensors, handle = store.get(ref, device="cpu", names=[layout.aux_feature])
    store.release(handle, reason="probe")
    layers = list(contract.aux_layer_ids)
    shape = (-1, len(layers), contract.target_hidden_size)
    print(
        f"server captured layers {layers} as {layout.aux_feature} "
        f"{tuple(tensors[layout.aux_feature].shape)}"
    )
    return tensors[layout.aux_feature].float().reshape(shape).cpu(), layers


def _gap(mine, theirs):
    """Per layer: largest |difference| over the largest reference value."""
    mine, theirs = mine.float(), theirs.float()
    widest = tuple(range(1, theirs.ndim))
    scale = theirs.abs().amax(dim=widest).clamp_min(1e-6)
    return (mine - theirs).abs().amax(dim=widest) / scale


def _noisy(target, tokens, taps):
    """The taps once every layer's output carries noise: one ``[n, L, H]`` per level."""
    import torch

    generator = torch.Generator().manual_seed(1)
    states = []
    for level in NOISE:

        def perturb(module, args, output):
            state = output[0] if isinstance(output, tuple) else output
            noise = torch.randn(state.shape, generator=generator).to(state)
            rms = state.float().pow(2).mean().sqrt().to(state)
            state = state + level * rms * noise
            return (state, *output[1:]) if isinstance(output, tuple) else state

        handles = [
            layer.register_forward_hook(perturb) for layer in target.stack.layers
        ]
        try:
            target.reset()
            with torch.no_grad():
                out = target.run(tokens, 0)
            states.append(target.states(out, taps, slice(None))[0].float().cpu())
        finally:
            for handle in handles:
                handle.remove()
    return states


def analyze(name, captured, captured_ids, tokens, target, draft):
    """Rebuild K/V from ``captured`` taps and score them against the target's cache."""
    import torch
    from inference.acceptance import _TappedKV

    taps, layers = list(draft.target_layer_ids), list(draft.kv_layer_ids)
    print(f"\n== {name}: capture ids {captured_ids}, paired kv layers {layers}")
    if captured_ids != taps:
        print("FAILED: the server did not capture the draft's target_layer_ids")
        return False
    target.reset()  # the cache must hold this prompt and nothing else
    out = target.run(tokens, 0)
    entered = target.states(out, taps, slice(None))  # [1, n, L, H] on the target
    positions = torch.arange(len(tokens), device=target.home)[None]
    module = _TappedKV(draft.to(target.home), target).module
    dtype = next(module.parameters()).dtype
    from_capture = module(captured.to(target.home, dtype)[None], positions)
    from_target = module(entered, positions)
    home = target.home
    cache = tuple(
        torch.stack(
            [
                getattr(target.cache.layers[layer], name).to(home)
                for layer in layers
            ]
        ).float()
        for name in ("keys", "values")
    )
    # How far a one-layer error lands from the cache on this very target: the
    # capture has to sit clearly on the right side of that margin.
    margins = [float("inf")] * len(taps)
    for shift in (-1, 1):
        wrong = target.states(out, [tap + shift for tap in taps], slice(None))
        for built, cached in zip(module(wrong, positions), cache):
            for index in range(len(taps)):
                margins[index] = min(
                    margins[index], _gap(built[index], cached[index]).item()
                )
    captured = captured.to(entered.device).float()

    # Taps arrive [n, L, H]: a row of the comparison is one layer, every token.
    def flat(tensor):
        return tensor.float().permute(1, 0, 2).reshape(len(taps), -1)

    mine, theirs = flat(captured), flat(entered[0])
    difference = (mine - theirs).abs().amax(dim=1)
    difference = difference / theirs.abs().amax(dim=1).clamp_min(1e-6)
    cosine = torch.nn.functional.cosine_similarity(mine, theirs, dim=1)
    # Which layer's input each server tap is nearest: that still says "its own"
    # when the numbers have drifted.
    depth, best, nearest = len(target.stack.layers), cosine.tolist(), [0] * len(taps)
    for shift in NEARBY:
        wanted = [
            (index, tap + shift)
            for index, tap in enumerate(taps)
            if 0 <= tap + shift < depth
        ]
        if not wanted:
            continue
        moved = target.states(out, [layer for _, layer in wanted], slice(None))[0]
        for row, (index, _) in enumerate(wanted):
            near = torch.nn.functional.cosine_similarity(
                mine[index],
                moved[:, row].float().reshape(-1).to(mine.device),
                dim=0,
            ).item()
            if near > best[index]:
                best[index], nearest[index] = near, shift
    # Drift can grow along the sequence instead of with depth: the same
    # comparison by position, every layer.
    count = len(tokens)
    width = 8 if count % 8 == 0 else count
    by_position = torch.nn.functional.cosine_similarity(
        captured.reshape(count, -1), entered[0].float().reshape(count, -1), dim=1
    )
    print(
        "server tap cosine by position, every layer,"
        f" {width} tokens per number:"
        " " + " ".join(f"{value:.4f}" for value in by_position.view(-1, width).mean(1).tolist())
    )
    # The noise runs replace the target's cache; ``cache`` above is the clean one.
    noise = torch.stack(
        [
            torch.nn.functional.cosine_similarity(
                theirs, flat(state.to(theirs.device)), dim=1
            )
            for state in _noisy(target, tokens, taps)
        ]
    )
    print(
        "  tap  kv layer | server tap vs own input: rel diff, cosine"
        f" | own input under {NOISE[0]:.1%}, {NOISE[1]:.0%} noise: cosine"
        " | nearest"
    )
    print("        | K vs cache: server, own | V likewise | one-layer error")
    ok, own, server, lowest, lost = True, 0.0, 0.0, 1.0, []
    for index, (tap, layer) in enumerate(zip(taps, layers)):
        pairs = {
            (side, name): _gap(built[name][index], cached[index]).item()
            for side, built in enumerate((from_capture, from_target))
            for name, cached in enumerate(cache)
        }
        good = all(
            pairs[(0, name)] <= TOLERANCE and pairs[(0, name)] < 0.5 * margins[index]
            for name in range(2)
        )
        if not good and any(
            pairs[(0, name)] >= margins[index] for name in range(2)
        ):
            lost.append(layer)  # as far from the cache as a one-layer error
        ok = ok and good
        own = max(own, pairs[(1, 0)], pairs[(1, 1)])
        server = max(server, pairs[(0, 0)], pairs[(0, 1)])
        lowest = min(lowest, cosine[index].item())
        flag = (
            ""
            if good
            else "   <-- as far as a one-layer error"
            if layer in lost
            else "   <-- over tolerance"
        )
        print(
            f"  {tap:>3}  {layer:>8}"
            f" | {difference[index]:.4f}, {cosine[index]:.6f}"
            f" | {noise[0, index]:.4f}, {noise[1, index]:.4f}"
            f" | {nearest[index]:+d}"
            f" | {pairs[(0, 0)]:.4f}, {pairs[(1, 0)]:.4f}"
            f" | {pairs[(0, 1)]:.4f}, {pairs[(1, 1)]:.4f}"
            f" | {margins[index]:.4f}{flag}"
        )
    if any(nearest):
        print(
            "tap ids: WRONG, a server tap is nearer another layer's input "
            f"(offsets {nearest})"
        )
    elif lost:
        print(
            "tap ids: UNCLEAR at layers "
            f"{lost}: their server taps sit as far from the cache as a one-layer error"
        )
    else:
        print("tap ids: every server tap is nearest the input of its own layer")
    print(
        f"K/V rebuilt from the HF copy's own taps: at most {own:.4f} from its "
        f"cache; from the server's taps: at most {server:.4f}"
    )
    below = [int((cosine < noise[level]).sum()) for level in range(len(NOISE))]
    print(
        f"server cosine below the HF copy's own under {NOISE[0]:.1%} / "
        f"{NOISE[1]:.0%} noise at {below[0]} / {below[1]} of {len(taps)} layers"
    )
    if ok:
        print("PROBE OK")
    elif own > TOLERANCE:
        print(f"PROBE FAILED: the rebuild itself sits {own:.4f} from the cache")
    else:
        where = (
            f"every layer by more than {NOISE[0]:.1%} noise moves the HF copy's own"
            if below[0] == len(taps)
            else f"no layer by more than {NOISE[-1]:.0%} noise moves the HF copy's own"
            if below[-1] == 0
            else "some layers beyond what noise moves the HF copy's own, some within"
        )
        print(
            "PROBE FAILED: the server's taps differ from the HF copy's own layer "
            f"inputs (cosine {lowest:.4f} at worst), {where}"
        )
    return ok


def _prompt(args, vocab_size):
    """The prompt's token ids, and a line saying what they are."""
    import torch

    if args.random_prompt:
        ids = torch.randint(
            4,
            int(vocab_size),
            (args.prompt_tokens,),
            generator=torch.Generator().manual_seed(args.seed),
        ).tolist()
        return ids, f"{len(ids)} random token ids (seed {args.seed})"
    text = PROMPT
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as handle:
            text = handle.read()
    if args.prompt:
        text = args.prompt
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.target_model_path
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][: args.prompt_tokens]
    return ids, f"{len(ids)} tokens of text, starting {text[:72]!r}"


def _save(args) -> int:
    """The server's half: keep the taps, for --load-taps once the server is down."""
    import torch
    from specforge.modeling.auto import AutoDraftModelConfig

    config = AutoDraftModelConfig.from_file(args.draft_model_config)
    if not (getattr(config, "dflash_config", None) or {}).get("tkv", False):
        print(f"{args.draft_model_config} is not a tkv draft")
        return 2
    tokens, note = _prompt(args, config.vocab_size)
    print(f"prompt: {note}")
    captured, captured_ids = _capture(
        args.server_url,
        args.target_model_path,
        args.draft_model_config,
        tokens,
        args.timeout,
    )
    # Without the HF copy only gross faults show: non-finite taps, or one
    # layer's taps standing in for another's.
    print(f"captured taps {tuple(captured.shape)} {captured.dtype}")
    count = len(captured_ids)
    ok = bool(torch.isfinite(captured).all())
    for index, layer in enumerate(captured_ids):
        rms = captured[:, index].pow(2).mean().sqrt().item()
        nearest = min(
            (
                _gap(captured[:, index], captured[:, other]).max().item()
                for other in range(count)
                if other != index
            ),
            default=float("inf"),
        )
        same = nearest <= 1e-3
        print(
            f"  tap {layer:>3}: rms {rms:.4f}, nearest other tap {nearest:.4f}"
            f"{'   <-- the same taps as another layer' if same else ''}"
        )
        ok = ok and not same
    saved = {"tokens": tokens, "taps": captured, "ids": captured_ids, "prompt": note}
    torch.save(saved, args.save_taps)
    print(
        f"CAPTURE SAVED to {args.save_taps}: stop the server, analyse with --load-taps"
        if ok
        else f"CAPTURE FAILED, kept in {args.save_taps}"
    )
    return 0 if ok else 1


def _selftest(tokens, note, target, draft) -> int:
    """The analysis on the HF copy alone.

    Its own layer input has to pass and the same taps one layer early have to
    fail.
    """
    out = target.run(tokens, 0)
    taps = list(draft.target_layer_ids)
    right = target.states(out, taps, slice(None))[0].float().cpu()
    early = target.states(out, [tap - 1 for tap in taps], slice(None))[0].float().cpu()
    print(
        f"selftest on the HF copy alone, {note}; tolerance {TOLERANCE:.0%}"
    )
    passed = analyze(
        "the layer's own input (must pass)", right, taps, tokens, target, draft
    )
    rejected = not analyze(
        "one layer too early (must fail)", early, taps, tokens, target, draft
    )
    print("SELFTEST OK" if passed and rejected else "SELFTEST FAILED")
    return 0 if passed and rejected else 1


def main(argv=None) -> int:
    args = _parse_args(argv)

    import torch
    from inference import acceptance
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.modeling.target.target_kv import check_tkv_target

    missing = [
        flag
        for flag, value in (
            ("--target-model-path", args.target_model_path),
            ("--draft-model-config", args.draft_model_config),
        )
        if not value
    ]
    if missing:
        print(f"need {', '.join(missing)}")
        return 2
    if args.save_taps:
        return _save(args)
    if not (args.selftest or args.server_url or args.load_taps):
        print("need --server-url, --load-taps or --selftest")
        return 2
    devices = (
        [part.strip() for part in args.target_devices.split(",")]
        if args.target_devices
        else [
            "npu"
            if getattr(torch, "npu", None) and torch.npu.is_available()
            else "cpu"
        ]
    )
    draft = AutoDraftModel.from_config(
        AutoDraftModelConfig.from_file(args.draft_model_config),
        torch_dtype=torch.bfloat16,
    )
    if not getattr(draft, "tkv", False):
        print(f"{args.draft_model_config} is not a tkv draft")
        return 2
    model = acceptance.load_target(
        args.target_model_path, dtype=torch.bfloat16, devices=devices
    )
    # Place the layers before Target: it records where the head lives.
    acceptance.place_layers(model, devices)
    target = acceptance.Target(model)
    check_tkv_target(draft, target.model.config)
    acceptance.check_quantized(target.model)
    projections = [
        getattr(target.stack.layers[layer].self_attn.k_proj, "kind", "FLOAT")
        for layer in draft.kv_layer_ids
    ]
    print(
        f"HF copy of the target over {devices}; K/V projections {projections}; "
        f"draft taps {list(draft.target_layer_ids)}"
    )
    tokens, note = _prompt(args, draft.config.vocab_size)
    if args.selftest:
        return _selftest(tokens, note, target, draft)
    if args.load_taps:
        saved = torch.load(args.load_taps, weights_only=True)
        tokens, captured, captured_ids = saved["tokens"], saved["taps"], saved["ids"]
        print(f"prompt: {saved.get('prompt', f'{len(tokens)} tokens')}")
        name = f"capture from {args.load_taps}"
    else:
        print(f"prompt: {note}")
        captured, captured_ids = _capture(
            args.server_url,
            args.target_model_path,
            args.draft_model_config,
            tokens,
            args.timeout,
        )
        name = "server capture"
    ok = analyze(name, captured, captured_ids, tokens, target, draft)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
