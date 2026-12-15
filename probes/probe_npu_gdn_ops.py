#!/usr/bin/env python3
"""Probe: which NPU kernels can stand in for the torch GDN and MoE paths the evaluator runs?

inference/acceptance.py forces every target onto HF's torch kernels on NPU.  For a GDN target
that is about a thousand operators per GDN layer and, with many experts, more than a thousand
per MoE layer.  SGLang serves the same models on NPU with CANN ops instead.  This probe asks, on
the device and in the image the evaluator will use:

  1. which of those ops are here, and with what schema;
  2. whether each reproduces the stock HF layer on the same device, step by step: outputs, conv
     state, recurrent state, and the recurrent state after every token of a verify chunk (what
     lets a rejection roll the state back without a replay forward);
  3. how long one layer forward takes on each path.

The conventions the op docs leave open (beta before or after the sigmoid, the state layout, the
expert count format) are settled by trying each and keeping what matches.

Nothing is written to disk.  Run inside the image, on one NPU:
  python probes/probe_npu_gdn_ops.py
  python probes/probe_npu_gdn_ops.py --selftest     # CPU: the harness only, every NPU op reports missing

A path is accepted when it stays within TOLERANCE of the stock layer on every step.  Exit code 0
only when the prefill, the per-step and the MoE path are all accepted; the last lines name the
paths and the conventions for the evaluator to hard-code.
"""

import argparse
import re
import statistics
import sys
import time
import types

import torch
import torch.nn.functional as F

TOLERANCE = 0.05
CHUNKS = (8, 1, 3, 5, 2, 7, 4, 6)  # tokens per step after the prefill, cycled
OPS = re.compile(
    "conv1d|gated_delta_rule|rms_norm|swiglu|moe_init_routing|grouped_matmul|moe_finalize"
    "|moe_token_unpermute|moe_compute_expert"
)
FALLBACKS = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "FusedRMSNormGated",
)
MOE_OPS = ("npu_grouped_matmul", "npu_swiglu", "npu_moe_finalize_routing")
BASELINES = ("torch recurrence", "padded bmm")


def first(error):
    return f"{type(error).__name__}: {str(error).splitlines()[0][:70]}"


def describe(error):
    """An error for the table: its type, then the whole message minus torch's list of backends (an op says which schema it wanted)."""
    lines = [line for line in (str(error).splitlines() or [""]) if "registered at" not in line]
    return "\n".join([f"{type(error).__name__}: {lines[0]}"] + ["      " + line for line in lines[1:]])


def inventory():
    """The NPU ops of interest, each with the schema of its overloads; returns them by name."""
    import transformers

    print(f"torch {torch.__version__}, transformers {transformers.__version__}")
    try:
        import torch_npu

        print(f"torch_npu {torch_npu.__version__}")
    except ImportError:
        print("torch_npu: not installed")
    ops = {}
    for name in torch._C._dispatch_get_all_op_names():
        namespace, _, overload = name.partition("::")
        short = overload.split(".")[0]  # one name per overload: npu::npu_grouped_matmul.List
        if namespace == "npu" and OPS.search(short):
            ops.setdefault(short, getattr(torch.ops.npu, short))
    for packet in ops.values():
        for overload in packet.overloads():
            print(" ", getattr(packet, overload)._schema)
    if not ops:
        print("  no npu:: op matches", OPS.pattern)
    for module in ("sgl_kernel_npu", "triton_ascend"):
        try:
            __import__(module)
            print(f"{module}: importable")
        except Exception as error:
            print(f"{module}: {first(error)}")
    return ops


def pick_device():
    if getattr(torch, "npu", None) is not None and torch.npu.is_available():
        return torch.device("npu:0")
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def gap(mine, theirs):
    """Relative distance between two tensors."""
    mine, theirs = mine.float().flatten(), theirs.float().flatten()
    return ((mine - theirs).norm() / theirs.norm().clamp(min=1e-6)).item()


def milliseconds(fn, sync, reps):
    for _ in range(3):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def l2norm(x):
    """HF's torch l2norm, in fp32, back to the input dtype."""
    x = x.float()
    return (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def inputs(tokens, steps, hidden, dtype, device):
    """A prefill of ``tokens`` rows, then ``steps`` chunks whose lengths cycle through CHUNKS."""
    generator = torch.Generator().manual_seed(1)
    lengths = (tokens,) + tuple(CHUNKS[i % len(CHUNKS)] for i in range(steps))
    return [torch.randn(1, n, hidden, generator=generator).to(dtype).to(device) for n in lengths]


# ---- GDN ---------------------------------------------------------------------------------------


def gdn_layer(shape, device, dtype):
    """One HF GDN layer with random weights, its kernels left on the torch path."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    for name in FALLBACKS:
        setattr(hf, name, None)
    config = types.SimpleNamespace(
        hidden_size=shape["hidden"],
        linear_num_value_heads=shape["v_heads"],
        linear_num_key_heads=shape["k_heads"],
        linear_key_head_dim=shape["dim"],
        linear_value_head_dim=shape["dim"],
        linear_conv_kernel_dim=shape["kernel"],
        hidden_act="silu",
        rms_norm_eps=1e-6,
        dtype=dtype,
    )
    torch.manual_seed(0)
    layer = hf.Qwen3_5GatedDeltaNet(config, 0).to(device=device, dtype=dtype).eval().requires_grad_(False)
    # the stock init forgets within a token or two, which hides state errors
    layer.A_log.uniform_(-3.0, 0.0)
    return layer


class Stock:
    """The evaluator's path today: the HF forward on the cache a linear-attention layer expects."""

    def __init__(self, layer):
        self.layer = layer
        self.reset()

    def reset(self):
        from transformers.cache_utils import LinearAttentionLayer

        self.held = LinearAttentionLayer()

    def step(self, x):
        held = self.held
        cache = types.SimpleNamespace(
            layers=[held],
            has_previous_state=lambda index: held.has_previous_state,
            update_conv_state=lambda state, index: held.update_conv_state(state),
            update_recurrent_state=lambda state, index: held.update_recurrent_state(state),
        )
        out = self.layer(x, cache_params=cache)
        width = self.layer.conv_kernel_size - 1
        conv = held.conv_states[..., -width:].transpose(1, 2).clone()
        return out, conv, held.recurrent_states.transpose(-1, -2).clone()


class Plug:
    """The layer's projections, conv, gating and norm in torch, with the delta rule plugged in.

    The state sits in the op's layout: the last ``kernel - 1`` conv inputs ``[B, K-1, D]`` and the
    recurrent state ``[B, Nv, Dv, Dk]``.  A core returns the output, the new state in that layout
    (``None`` keeps the one it updated in place) and the state after each token or ``None``.
    ``core`` may be swapped between steps.
    """

    def __init__(self, layer, core):
        self.layer, self.core = layer, core

    def reset(self, x):
        layer = self.layer
        self.conv = x.new_zeros(x.shape[0], layer.conv_kernel_size - 1, layer.conv_dim)
        self.rec = torch.zeros(
            x.shape[0], layer.num_v_heads, layer.head_v_dim, layer.head_k_dim, dtype=x.dtype, device=x.device
        )

    def step(self, x):
        layer = self.layer
        batch, length = x.shape[:2]
        heads, dim = layer.num_v_heads, layer.head_k_dim
        qkv = layer.in_proj_qkv(x)
        full = torch.cat([self.conv, qkv], dim=1)
        mixed = F.conv1d(full.transpose(1, 2), layer.conv1d.weight, layer.conv1d.bias, groups=layer.conv_dim)
        mixed = F.silu(mixed).transpose(1, 2)
        self.conv = full[:, -(layer.conv_kernel_size - 1) :]
        query, key, value = torch.split(mixed, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
        repeat = heads // layer.num_k_heads
        query = l2norm(query.view(batch, length, layer.num_k_heads, dim)).repeat_interleave(repeat, dim=2)
        key = l2norm(key.view(batch, length, layer.num_k_heads, dim)).repeat_interleave(repeat, dim=2)
        value = value.view(batch, length, heads, dim)
        g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(x).float() + layer.dt_bias)
        logits = layer.in_proj_b(x)
        out, self.rec, inter = self.core(query, key, value, g, logits, self.rec)
        z = layer.in_proj_z(x).view(-1, dim)
        out = layer.norm(out.reshape(-1, dim), z).view(batch, length, -1)
        return layer.out_proj(out), self.conv, self.rec.clone(), inter


def core_torch(query, key, value, g, logits, rec):
    """The recurrence by definition: one token at a time, fp32 state."""
    state = rec.float()
    scale = query.shape[-1] ** -0.5
    outs, inters = [], []
    for t in range(query.shape[1]):
        k, v = key[:, t].float(), value[:, t].float()
        state = state * g[:, t].exp()[..., None, None]
        delta = logits[:, t, :, None].sigmoid() * (v - (state * k[..., None, :]).sum(-1))
        state = state + delta[..., None] * k[..., None, :]
        outs.append((state * (query[:, t].float() * scale)[..., None, :]).sum(-1))
        inters.append(state)
    return torch.stack(outs, 1).to(value.dtype), state.to(rec.dtype), torch.stack(inters, 1).to(rec.dtype)


def core_chunk(op):
    """The chunked op on one sequence: q and k normalised, beta after the sigmoid."""

    def core(query, key, value, g, logits, rec):
        batch, length = query.shape[:2]
        flat = batch * length
        out, last = op(
            query.reshape(flat, *query.shape[2:]),
            key.reshape(flat, *key.shape[2:]),
            value.reshape(flat, *value.shape[2:]),
            beta=logits.sigmoid().reshape(flat, -1).to(value.dtype),
            initial_state=rec,
            actual_seq_lengths=torch.full((batch,), length, dtype=torch.int32, device=query.device),
            scale=query.shape[-1] ** -0.5,
            g=g.reshape(flat, -1).float(),
        )
        return out.view(batch, length, *value.shape[2:]), last, None

    return core


def core_recurrent(op, packed, sigmoid, flip, accepted=None):
    """The recurrent op on a chunk of at most 8 tokens.

    ``packed`` is SGLang's call (q, k, v in one tensor, the state after every token written out),
    otherwise the ops-transformer signature.  ``sigmoid`` sends beta after the sigmoid, ``flip``
    reads the state's last two dims the other way round, and ``accepted`` exercises
    ``num_accepted_tokens`` with that count.
    """

    def core(query, key, value, g, logits, rec):
        batch, length = query.shape[:2]
        heads, dim = value.shape[2:]
        flat = batch * length
        state = rec.transpose(-1, -2) if flip else rec
        beta = (logits.sigmoid() if sigmoid else logits).to(value.dtype)
        lengths = torch.full((batch,), length, dtype=torch.int32, device=query.device)
        slots = torch.zeros(batch, length, dtype=torch.int32, device=query.device)
        if not packed:
            out = op(
                query.reshape(flat, heads, dim),
                key.reshape(flat, heads, dim),
                value.reshape(flat, heads, dim),
                beta.reshape(flat, heads),
                state,
                lengths,
                slots.reshape(flat),
                g.reshape(flat, heads).float(),
                None,
                None,
                dim**-0.5,
            )
            return out.view(batch, length, heads, dim), rec, None
        inter = torch.empty(flat, heads, dim, dim, dtype=rec.dtype, device=rec.device)
        taken = lengths if accepted is None else torch.full_like(lengths, accepted)
        out = op(
            torch.cat([query.flatten(2), key.flatten(2), value.flatten(2)], -1),
            state,
            beta=beta,
            scale=dim**-0.5,
            actual_seq_lengths=lengths,
            ssm_state_indices=slots,
            nk=heads,
            nv=heads,
            intermediate_state=inter,
            cache_indices=torch.arange(batch, dtype=torch.int32, device=query.device),
            num_accepted_tokens=taken,
            g=g.float(),
        )
        if isinstance(out, (tuple, list)) and len(out) == 2 and out[1].shape == rec.shape:
            out, rec = out[0], (out[1].transpose(-1, -2) if flip else out[1])
        return out.reshape(batch, length, heads, dim), rec, inter.view(batch, length, heads, dim, dim)

    return core


def track(layer, prefill, step, chunks):
    """Every step's output and states, the prefill and the steps each on their own core."""
    plug = Plug(layer, prefill)
    plug.reset(chunks[0])
    rows = [plug.step(x) for x in chunks[:1]]
    plug.core = step
    return rows + [plug.step(x) for x in chunks[1:]]


def against(seen, ref):
    """The largest gap over the steps, for the outputs, the conv states and the recurrent states."""
    return [max(gap(row[i], want[i]) for row, want in zip(seen, ref)) for i in range(3)]


def tokenwise(stock, chunks):
    """The stock layer one token at a time over the first verify chunk: per-token outputs, states."""
    stock.reset()
    for x in chunks[:1]:
        stock.step(x)
    outs, recs = [], []
    for t in range(chunks[1].shape[1]):
        out, _, rec = stock.step(chunks[1][:, t : t + 1])
        outs.append(out)
        recs.append(rec.clone())
    return torch.cat(outs, 1), torch.stack(recs, 1)


def settle(layer, chunks, ref, candidates):
    """The first convention whose first verify step matches the stock layer after an exact prefill."""
    failures = []
    for convention, core in candidates:
        plug = Plug(layer, core_torch)
        plug.reset(chunks[0])
        plug.step(chunks[0])
        plug.core = core
        try:
            out, _, rec, _ = plug.step(chunks[1])
        except Exception as error:
            failures.append(f"{convention}: {describe(error)}")
            continue
        on, state = gap(out, ref[1][0]), gap(rec, ref[1][2])
        if max(on, state) < TOLERANCE:
            return convention, failures
        failures.append(f"{convention}: output {on:.3f}, state {state:.3f}")
    return None, failures


def commits(layer, chunks, core, step_rec):
    """Which token's state is left after a call with ``num_accepted_tokens`` = 3."""
    plug = Plug(layer, core_torch)
    plug.reset(chunks[0])
    plug.step(chunks[0])
    plug.core = core
    _, _, rec, _ = plug.step(chunks[1])
    at = min(range(step_rec.shape[1]), key=lambda t: gap(rec, step_rec[:, t]))
    return at + 1, gap(rec, step_rec[:, at])


def gdn(args, ops, device, dtype, sync):
    shape = dict(hidden=args.hidden, k_heads=16, v_heads=32, dim=128, kernel=4)
    layer = gdn_layer(shape, device, dtype)
    chunks = inputs(args.tokens, args.steps, shape["hidden"], dtype, device)
    stock = Stock(layer)
    stock.reset()
    ref = [stock.step(x) for x in chunks]
    step_out, step_rec = tokenwise(stock, chunks)
    stock_ms = (
        milliseconds(lambda: (stock.reset(), stock.step(chunks[0])), sync, args.reps),
        milliseconds(lambda: stock.step(chunks[1]), sync, args.reps),
    )
    print(f"\nGDN layer {shape}: {args.tokens} prefill tokens, {args.steps} steps of {CHUNKS} tokens")
    print(
        f"  stock, chunked against token by token: output {gap(ref[1][0], step_out):.4f},"
        f" state {gap(ref[1][2], step_rec[:, -1]):.4f}  (noise floor)"
    )
    print(f"  {'path':<52} {'output':>7} {'conv':>7} {'state':>7} {'per-step':>8} {'prefill ms':>10} {'step ms':>8}")
    print(f"  {'stock HF, torch kernels':<52} {'':>7} {'':>7} {'':>7} {'':>8} {stock_ms[0]:>10.2f} {stock_ms[1]:>8.2f}")

    rows = {}

    def measure(name, prefill, step):
        try:
            seen = track(layer, prefill, step, chunks)
            out, conv, rec = against(seen, ref)
            per = None
            if seen[1][3] is not None:
                inter = seen[1][3]
                per = min(gap(inter, step_rec), gap(inter.transpose(-1, -2), step_rec))
            plug = Plug(layer, prefill)
            pre = milliseconds(lambda: (plug.reset(chunks[0]), plug.step(chunks[0])), sync, args.reps)
            plug.core = step
            post = milliseconds(lambda: plug.step(chunks[1]), sync, args.reps)
        except Exception as error:
            print(f"  {name:<52} {describe(error)}")
            rows[name] = None
            return None
        ok = max(out, conv, rec) < TOLERANCE and (per is None or per < TOLERANCE)
        shown = "-" if per is None else f"{per:.4f}"
        print(
            f"  {name:<52} {out:>7.4f} {conv:>7.4f} {rec:>7.4f} {shown:>8}"
            f" {pre:>10.2f} {post:>8.2f}{'' if ok else '   <-- over tolerance'}"
        )
        rows[name] = dict(ok=ok, pre=pre, post=post, per=per)
        return rows[name]

    measure("torch recurrence", core_torch, core_torch)
    chunk = ops.get("npu_chunk_gated_delta_rule")
    if chunk is not None:
        measure("npu_chunk_gated_delta_rule", core_chunk(chunk), core_chunk(chunk))
    op = ops.get("recurrent_gated_delta_rule")
    if op is not None:
        candidates = [
            ((packed, sigmoid, flip), core_recurrent(op, packed, sigmoid, flip))
            for packed in (True, False)
            for sigmoid in (False, True)
            for flip in (False, True)
        ]
        convention, failures = settle(layer, chunks, ref, candidates)
        for failure in failures:
            print("   ", failure)
        name = "npu.recurrent_gated_delta_rule" + (f", packed/sigmoid/flip={convention}" if convention else "")
        if convention is None:
            print(f"  {name}: no convention matches")
            rows[name] = None
        else:
            fused = rows.get("npu_chunk_gated_delta_rule")
            prefill = core_chunk(chunk) if fused and fused["ok"] else core_torch
            row = measure(name, prefill, core_recurrent(op, *convention))
            if row and row["ok"]:
                token, distance = commits(layer, chunks, core_recurrent(op, *convention, accepted=3), step_rec)
                print(f"   num_accepted_tokens=3 leaves the state after token {token} of {chunks[1].shape[1]} (gap {distance:.4f})")
    return dict(stock=stock_ms, rows=rows)


# ---- MoE ---------------------------------------------------------------------------------------


def bmm_moe(x, index, weight, gate_up, down):
    """Sort the (token, slot) pairs by expert, one bmm over the experts, gather back."""
    top_k = index.shape[1]
    flat = index.reshape(-1)
    order = torch.argsort(flat)
    experts = flat[order]
    counts = torch.nn.functional.one_hot(flat, gate_up.shape[0]).sum(0)
    first = torch.cumsum(counts, 0) - counts
    slot = torch.arange(len(flat), device=flat.device) - first[experts]
    width = len(flat) if len(flat) <= 64 else int(counts.max())
    padded = x.new_zeros(gate_up.shape[0], width, x.shape[1])
    padded[experts, slot] = x[order // top_k]
    gate, up = torch.bmm(padded, gate_up.transpose(1, 2)).chunk(2, dim=-1)
    out = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))
    pairs = out[experts, slot] * weight.reshape(-1)[order, None]
    return pairs[torch.argsort(order)].view(x.shape[0], top_k, -1).sum(1).to(x.dtype)


def npu_moe(ops, version, kind, swap):
    """SGLang's bf16 MoE: route, grouped matmul, swiglu, grouped matmul, combine.

    ``kind`` is the op's ``group_list_type``: 0 per-expert counts, 1 cumulative.  ``swap`` puts
    the up rows before the gate rows in the fused weight.
    """
    init = ops["npu_moe_init_routing_v2" if version == 2 else "npu_moe_init_routing"]
    grouped, act, combine = (ops[name] for name in MOE_OPS)

    def run(x, index, weight, gate_up, down):
        experts, top_k = gate_up.shape[0], index.shape[1]
        index = index.to(torch.int32)
        if version == 2:
            h, row, counts, _ = init(
                x,
                index,
                active_num=x.shape[0] * top_k,
                expert_num=experts,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, experts],
                quant_mode=-1,
            )
        else:
            rows = torch.arange(x.shape[0] * top_k, dtype=torch.int32, device=x.device)
            h, row, expanded = init(
                x, row_idx=rows.view(top_k, -1).permute(1, 0).contiguous(), expert_idx=index, active_num=x.shape[0]
            )
            counts = ops["npu_moe_compute_expert_tokens"](expanded, experts)
        counts = counts.to(torch.int64)
        if kind == 1:
            counts = counts.cumsum(0)
        if swap:
            half = gate_up.shape[1] // 2
            gate_up = torch.cat([gate_up[:, half:], gate_up[:, :half]], 1)
        step = dict(bias=None, split_item=2, group_list_type=kind, group_type=0, group_list=counts, output_dtype=x.dtype)
        h = grouped(x=[h], weight=[gate_up.permute(0, 2, 1)], **step)[0]
        h = act(h)
        h = grouped(x=[h], weight=[down.permute(0, 2, 1)], **step)[0]
        out = combine(
            h,
            skip1=None,
            skip2=None,
            bias=None,
            scales=weight.to(x.dtype),
            expanded_src_to_dst_row=row,
            export_for_source_row=index,
        )
        return out[0] if isinstance(out, (list, tuple)) else out

    return run


def moe(args, ops, device, dtype, sync):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

    torch.manual_seed(2)
    config = types.SimpleNamespace(
        num_experts=args.experts,
        hidden_size=args.hidden,
        moe_intermediate_size=args.inner,
        hidden_act="silu",
        _experts_implementation="eager",
    )
    layer = hf.Qwen3_5MoeExperts(config).to(device=device, dtype=dtype).eval().requires_grad_(False)
    # a bare module keeps the torch.empty weights it was built with
    layer.gate_up_proj.normal_(std=0.02)
    layer.down_proj.normal_(std=0.02)
    generator = torch.Generator().manual_seed(3)
    cases = []
    for tokens in (args.top_k, args.tokens):
        probs = torch.randn(tokens, args.experts, generator=generator).to(device).float().softmax(-1)
        weight, index = probs.topk(args.top_k, -1)
        weight = (weight / weight.sum(-1, keepdim=True)).to(dtype)
        x = torch.randn(tokens, args.hidden, generator=generator).to(dtype).to(device)
        cases.append((x, index, weight))
    stock_ms = [milliseconds(lambda case=case: layer(*case), sync, args.reps) for case in cases]
    print(
        f"\nMoE {args.experts} experts, top {args.top_k}, hidden {args.hidden}, inner {args.inner};"
        f" gap and ms for {[case[0].shape[0] for case in cases]} tokens"
    )
    print(f"  {'path':<52} {'gap':>8} {'gap':>8} {'ms':>8} {'ms':>8}")
    print(f"  {'stock HF, per-expert loop':<52} {'':>8} {'':>8} {stock_ms[0]:>8.2f} {stock_ms[1]:>8.2f}")

    candidates = [("padded bmm", bmm_moe)]
    if set(MOE_OPS) <= ops.keys():
        if "npu_moe_init_routing_v2" in ops:
            candidates += [
                (f"npu moe v2, group_list_type={kind}, {'up' if swap else 'gate'} first", npu_moe(ops, 2, kind, swap))
                for kind in (0, 1)
                for swap in (False, True)
            ]
        if {"npu_moe_init_routing", "npu_moe_compute_expert_tokens"} <= ops.keys():
            candidates.append(("npu moe v1, group_list_type=0, gate first", npu_moe(ops, 1, 0, False)))
    ref = [layer(*case) for case in cases]
    rows = {}
    for name, run in candidates:
        try:
            got = [run(x, index, weight, layer.gate_up_proj, layer.down_proj) for x, index, weight in cases]
            gaps = [gap(mine, want) for mine, want in zip(got, ref)]
            ms = [
                milliseconds(lambda case=case: run(*case, layer.gate_up_proj, layer.down_proj), sync, args.reps)
                for case in cases
            ]
        except Exception as error:
            print(f"  {name:<52} {describe(error)}")
            rows[name] = None
            continue
        ok = max(gaps) < TOLERANCE
        print(
            f"  {name:<52} {gaps[0]:>8.4f} {gaps[1]:>8.4f} {ms[0]:>8.2f} {ms[1]:>8.2f}"
            f"{'' if ok else '   <-- over tolerance'}"
        )
        rows[name] = dict(ok=ok, ms=ms)
    return dict(stock=stock_ms, rows=rows)


# ---- verdict -----------------------------------------------------------------------------------


def fastest(rows, key, prefer=None):
    """The accepted NPU path with the lowest ``key``; the torch baselines do not count.

    ``prefer`` is a predicate the accepted paths are ranked by first: the step path that hands out
    the state after every token wins even if another is faster per call, since it removes the
    replay forward.
    """
    ok = [(not (prefer and prefer(row)), key(row), name) for name, row in rows.items() if row and row["ok"] and not name.startswith(BASELINES)]
    return min(ok)[2] if ok else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", help="default: the first NPU, else cuda, else cpu")
    parser.add_argument("--tokens", type=int, default=150, help="prefill length")
    parser.add_argument("--steps", type=int, default=12, help="verify chunks after the prefill")
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--inner", type=int, default=2048, help="MoE intermediate size")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--selftest", action="store_true", help="CPU, small shapes: the harness against the stock layer")
    args = parser.parse_args(argv)
    if args.selftest:
        args.device, args.hidden, args.inner, args.experts, args.top_k = "cpu", 256, 128, 16, 4
        args.tokens, args.steps, args.reps = 40, 6, 3
    ops = inventory()
    device = torch.device(args.device) if args.device else pick_device()
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    sync = getattr(torch.get_device_module(device.type), "synchronize", lambda: None)
    if device.type == "npu":
        print("device", torch.npu.get_device_name(device))
    print(f"running on {device} in {dtype}")
    with torch.no_grad():
        linear = gdn(args, ops, device, dtype, sync)
        experts = moe(args, ops, device, dtype, sync)

    print("\nverdict")
    if args.selftest:
        good = [name for name, part in zip(BASELINES, (linear, experts)) if (part["rows"].get(name) or {}).get("ok")]
        print("SELFTEST OK: the harness reproduces the stock layer" if len(good) == 2 else "SELFTEST FAILED: see the rows above")
        return 0 if len(good) == 2 else 1
    prefill = fastest(linear["rows"], lambda row: row["pre"])
    step = fastest(linear["rows"], lambda row: row["post"], prefer=lambda row: row["per"] is not None)
    expert = fastest(experts["rows"], lambda row: row["ms"][1])
    if prefill:
        print(f"gdn prefill: {prefill}, {linear['stock'][0]:.2f} -> {linear['rows'][prefill]['pre']:.2f} ms per layer")
    if step:
        row = linear["rows"][step]
        print(f"gdn step: {step}, {linear['stock'][1]:.2f} -> {row['post']:.2f} ms per layer")
        print(f"gdn state after every token of a verify chunk: {'yes' if row['per'] is not None else 'no'}")
    if expert:
        print(f"moe: {expert}, {experts['stock'][1]:.2f} -> {experts['rows'][expert]['ms'][1]:.2f} ms per layer at {args.tokens} tokens")
    missing = [part for part, path in (("gdn prefill", prefill), ("gdn step", step), ("moe", expert)) if not path]
    if not missing:
        print("PROBE OK")
        return 0
    print(f"PROBE FAILED: no NPU path for {', '.join(missing)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
