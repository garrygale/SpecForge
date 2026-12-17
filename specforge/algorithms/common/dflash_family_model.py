# coding=utf-8
"""DFlash-family training models and shared masking helpers."""

import os
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from specforge.core.chunking import checkpointed_chunk_reduce
from specforge.modeling.draft.dflash import (
    DFlashDraftModel,
    resolve_sliding_draft_causal,
)
from specforge.modeling.draft.flex_attention_backend import flex_attention_backend

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False
    BlockMask = None
    create_block_mask = None

# NPU workaround: flex_attention is not available on Ascend NPU.
if hasattr(torch, "npu") and torch.npu.is_available():
    FLEX_ATTENTION_AVAILABLE = False

_VALID_LOSS_TYPES = {
    "dflash",
    "dpace",
    "dpace-cumulative-confidence-only",
    "dpace-continuation-value-only",
}
_DPACE_LOSS_TYPES = _VALID_LOSS_TYPES - {"dflash"}
_VALID_LK_LOSS_TYPES = {None, "alpha", "lambda", "tv"}

class SelectorTerms(NamedTuple):
    """Additive selector objective and metric terms for one objective chunk."""

    ce_num: torch.Tensor
    probability_num: torch.Tensor
    correct_num: torch.Tensor
    weight_den: torch.Tensor
    covered_num: torch.Tensor

    @classmethod
    def zeros(cls, reference: torch.Tensor) -> "SelectorTerms":
        return cls(
            reference.new_zeros(()),
            reference.new_zeros(()),
            reference.new_zeros(()),
            reference.new_zeros(()),
            reference.new_zeros(()),
        )


class DFlashObjectiveTerms(NamedTuple):
    """Additive terms for ``OnlineDFlashModel``'s block objective.

    This tuple covers the standard DFlash and D-PACE loss variants, including
    the optional DFlash2 selector terms. It is not shared with Domino or DSpark;
    those models define separate objective reductions. The fields stay flat and
    tensor-only to satisfy ``checkpointed_chunk_reduce``'s chunk-function contract.
    """

    ce_loss_num: torch.Tensor
    tv_loss_num: torch.Tensor
    loss_den: torch.Tensor
    target_probability_num: torch.Tensor
    correct_num: torch.Tensor
    accuracy_den: torch.Tensor
    selector_ce_num: torch.Tensor
    selector_probability_num: torch.Tensor
    selector_correct_num: torch.Tensor
    selector_weight_den: torch.Tensor
    selector_covered_num: torch.Tensor


def compute_accept_len(
    pred_ids_4d: torch.Tensor,
    target_ids_4d: torch.Tensor,
    valid_mask_4d: torch.Tensor,
) -> torch.Tensor:
    """Compute per-block acceptance length."""
    correct = (pred_ids_4d == target_ids_4d) | (~valid_mask_4d)
    accept_prefix = correct.long().cumprod(dim=2) * valid_mask_4d.long()
    return accept_prefix.sum(dim=2).float()


def walk_anchor_chain(
    stop: torch.Tensor,
    anchorable: torch.Tensor,
    start: int,
    offset: int,
    label_shift: int,
    limit: Optional[int] = None,
) -> Tuple[List[int], int, List[int]]:
    """Walk the verification-renewal chain over per-candidate stop tables.

    ``stop[c, k]`` marks the block anchored at ``offset + c`` as stopping at
    slot ``k`` (first rejection or first uncensorable label); the caller
    pre-zeroes slots below the family's first proposal slot. A block with no
    stop slot is fully accepted and advances ``block_size + label_shift``.
    ``limit`` bounds the anchor positions (exclusive) so a fully-accepted
    block cannot jump across an unsupervised gap into the next span.
    Returns the visited anchors, the fully-accepted count, and each anchor's
    stop slot (``block_size`` when fully accepted).
    """

    block_size = stop.shape[-1]
    chain: List[int] = []
    steps: List[int] = []
    full_accepts = 0
    pos = start
    while (
        0 <= pos - offset < stop.shape[0]
        and bool(anchorable[pos - offset])
        and (limit is None or pos < limit)
    ):
        chain.append(pos)
        row = stop[pos - offset]
        hits = row.nonzero()
        step = block_size if hits.numel() == 0 else int(hits[0, 0])
        full_accepts += hits.numel() == 0
        steps.append(step)
        pos += step + label_shift
    return chain, full_accepts, steps


def _supervised_spans(mask: torch.Tensor) -> List[Tuple[int, int]]:
    """Half-open ``[start, end)`` runs of supervised positions."""

    zeros = torch.zeros(1, dtype=torch.long, device=mask.device)
    edges = torch.diff(mask.long(), prepend=zeros, append=zeros)
    starts = (edges == 1).nonzero().flatten().tolist()
    ends = (edges == -1).nonzero().flatten().tolist()
    return list(zip(starts, ends))


def _mined_segment_gate(segment_lens: torch.Tensor, block_size: int) -> torch.Tensor:
    """Hard per-cycle CE gate: keep the committed prefix (accepted proposals
    plus the recovery token), drop the rest — Draft-OPD's accepted stream."""

    slots = torch.arange(block_size, device=segment_lens.device)
    return (slots.view(1, 1, -1) < segment_lens.unsqueeze(-1)).float()


def _apply_mined_prev_override(
    prev_ids: torch.Tensor,
    proposal_ids: torch.Tensor,
    segment_lens: torch.Tensor,
) -> torch.Tensor:
    """Condition suffix slots on the draft's own proposals.

    Past a cycle's stop the GRU head conditions on what the draft actually
    proposed (serving's sequential state and Draft-OPD's replay of
    ``d_{m,<k}``), not on the teacher-forced ground truth.
    """

    block_size = prev_ids.shape[-1]
    slots = torch.arange(block_size, device=prev_ids.device).view(1, 1, -1)
    replace = (slots >= segment_lens.unsqueeze(-1)) & (slots > 0)
    shifted = torch.cat([prev_ids[:, :, :1], proposal_ids[:, :, :-1]], dim=-1)
    return torch.where(replace, shifted, prev_ids)


def create_dflash_sdpa_mask(
    anchor_positions,
    block_keep_mask,
    S,
    block_size,
    device,
    sliding_window: Optional[int] = None,
    sliding_draft_causal: bool = False,
    num_sinks: int = 0,
    hca: Optional[dict] = None,
    anchor_kv_entry: bool = False,
):
    """Construct a full, sliding, or HCA dense boolean DFlash mask.

    ``sliding_draft_causal`` selects the draft-half visibility of a sliding
    layer. ``False`` (the default, and what Domino serves) reproduces the
    served symmetric band ``[q-(W-1), q+W]`` inside the query's own block –
    draft positions may read their block's other elements, while the sliding
    lower bound still drops old positions. ``True`` keeps the legacy causal
    draft block (``[q-(W-1), q]``), which is what DFlash/DSpark serve; for
    ``W >= block_size`` it is identical to the historical causal mask.
    ``OnlineDFlashModel`` sets this from ``dflash_config.causal`` – the same
    field vLLM / vLLM-Ascend read – via ``resolve_sliding_draft_causal``.

    ``num_sinks`` appends always-visible trailing KV columns for the learned
    attention sinks, still gated by ``block_keep_mask`` so fully-masked query
    rows stay fully masked (their post-attention zeroing relies on it).

    ``hca`` (a resolved per-layer HCA spec: hop/win/max_entries) prepends
    compressed-entry columns, giving the KV axis
    ``[entries || context || draft || sinks]``. A query at absolute position
    ``t`` with band width ``sliding_window`` sees entry ``j`` iff
    ``j*hop < t+1-W`` (entries starting below the band; with W >= win+block
    this implies the entry is emitted) and ``j >= nE(b) - max_entries``
    (drop-oldest once the entry budget is exceeded). The raw band keeps the
    constant-width sliding rule above, so the seam carries at most ``win-1``
    doubly-counted tokens — the R2 rule shared with serving.

    ``anchor_kv_entry`` inserts one per-block draft-side entry after the
    context, giving the KV axis ``[hca entries || context || anchor entries ||
    draft || sinks]``. Entry ``i`` sits at the block's ``anchor - 1`` position
    and is visible only to that block's queries (following the context
    sliding-window rule) while the target's context at ``anchor - 1`` stays.
    """

    if sliding_window is not None and sliding_window <= 0:
        raise ValueError("sliding_window must be > 0")
    if hca is not None and sliding_window is None:
        raise ValueError("hca layers require a positive sliding_window band")
    num_entries = 0
    if hca is not None:
        hop = hca["hop"]
        win = hca["win"]
        max_entries = hca["max_entries"]
        num_entries = (S - win) // hop + 1 if S >= win else 0

    B, N = anchor_positions.shape
    anchor_entries = N if anchor_kv_entry else 0
    Q_LEN = N * block_size
    KV_LEN = num_entries + S + anchor_entries + N * block_size + num_sinks

    q_indices = torch.arange(Q_LEN, device=device).view(1, 1, -1, 1)  # (1, 1, Q_LEN, 1)
    kv_indices = torch.arange(KV_LEN, device=device).view(
        1, 1, 1, -1
    )  # (1, 1, 1, KV_LEN)

    q_block_ids = q_indices // block_size
    q_block_offsets = q_indices % block_size

    anchor_expanded = anchor_positions.view(B, 1, N, 1).repeat_interleave(
        block_size, dim=2
    )

    # Position index inside [context || draft || sinks]; negative on the
    # entry columns, which every base-segment mask excludes via in_base.
    base_indices = kv_indices - num_entries
    in_base = kv_indices >= num_entries

    mask_entry = None
    if hca is not None:
        if num_entries:
            entry_ids = torch.arange(num_entries, device=device).view(1, 1, 1, -1)
            band_lower = anchor_expanded + q_block_offsets - (sliding_window - 1)
            # Entries emitted by this sample's context: (anchor - win)//hop + 1.
            emitted = (anchor_expanded - win) // hop + 1
            emitted = torch.clamp(emitted, min=0)
            mask_entry = (entry_ids * hop < band_lower) & (
                entry_ids >= emitted - max_entries
            )
        else:
            mask_entry = torch.zeros(
                (B, 1, Q_LEN, num_entries), dtype=torch.bool, device=device
            )

    mask_context = in_base & (base_indices < S) & (base_indices < anchor_expanded)
    if sliding_window is not None:
        # The current draft token occupies one slot in the window.
        context_lower_bound = anchor_expanded + q_block_offsets - (sliding_window - 1)
        mask_context = mask_context & (base_indices >= context_lower_bound)

    mask_anchor_entry = None
    if anchor_entries:
        entry_ids = base_indices - S
        entry_columns = in_base & (entry_ids >= 0) & (entry_ids < anchor_entries)
        mask_anchor_entry = (
            entry_columns
            & (q_block_ids == entry_ids)
            & (anchor_expanded > 0)
        )
        if sliding_window is not None:
            entry_lower_bound = (
                anchor_expanded
                + q_block_offsets
                - (sliding_window - 1)
            )
            mask_anchor_entry = mask_anchor_entry & (
                (anchor_expanded - 1) >= entry_lower_bound
            )

    is_draft = in_base & (base_indices >= S + anchor_entries)
    kv_block_ids = (base_indices - S - anchor_entries) // block_size
    mask_draft = is_draft & (q_block_ids == kv_block_ids)
    if sliding_window is not None:
        kv_block_offsets = (base_indices - S - anchor_entries) % block_size
        # Both served bands share the sliding lower bound; they differ only in
        # their forward half. Domino serves sliding layers non-causally: the
        # symmetric band `[q-(W-1), q+W]` (Ascend FIA sparse_mode=4 with
        # pre_tokens=next_tokens=W; CUDA symmetrizes the same way). DFlash and
        # DSpark serve the causal band `[q-(W-1), q]`.
        draft_forward_reach = (
            q_block_offsets
            if sliding_draft_causal
            else q_block_offsets + sliding_window
        )
        mask_draft = mask_draft & (
            (kv_block_offsets >= q_block_offsets - (sliding_window - 1))
            & (kv_block_offsets <= draft_forward_reach)
        )

    valid_block = block_keep_mask.view(B, 1, N, 1).repeat_interleave(block_size, dim=2)

    row_mask = mask_context | mask_draft
    if mask_anchor_entry is not None:
        row_mask = row_mask | mask_anchor_entry
    if mask_entry is not None:
        mask_entry = F.pad(mask_entry, (0, KV_LEN - mask_entry.shape[-1]))
        row_mask = row_mask | mask_entry
    if num_sinks:
        row_mask = row_mask | (
            kv_indices >= num_entries + S + anchor_entries + N * block_size
        )
    final_mask = row_mask & valid_block
    return final_mask


def create_dflash_block_mask(
    anchor_positions,
    block_keep_mask,
    S,
    block_size,
    device,
    flex_block_size=None,
    sliding_window: Optional[int] = None,
    sliding_draft_causal: bool = False,
    num_sinks: int = 0,
    hca: Optional[dict] = None,
    anchor_kv_entry: bool = False,
):
    """Construct a full or sliding Flex Attention mask for DFlash training.

    ``sliding_draft_causal`` mirrors :func:`create_dflash_sdpa_mask` and is set
    from ``dflash_config.causal``. ``num_sinks`` mirrors the dense builder's
    always-visible trailing columns. ``hca`` is rejected: compressed layers
    train through the dense sdpa/eager mask only (see
    ``validate_dflash_attention_backend``).

    ``anchor_kv_entry`` mirrors the dense builder's per-block entry segment
    between the context and the draft keys.
    """

    if hca is not None:
        raise ValueError(
            "HCA (compressed_attention) layers cannot use flex attention; "
            "use attention_backend sdpa/eager."
        )
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError("sliding_window must be > 0")
    B, N = anchor_positions.shape
    anchor_entries = N if anchor_kv_entry else 0
    base_kv_len = S + anchor_entries + N * block_size

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        q_block_offset = q_idx % block_size
        safe_q_block_id = q_block_id.clamp(max=N - 1)
        anchor_pos = anchor_positions[b, safe_q_block_id]

        is_context = kv_idx < S
        # Strictly less than: matches inference where target_hidden[anchor_pos]
        # is not available as context.
        mask_context = is_context & (kv_idx < anchor_pos)
        if sliding_window is not None:
            # The current draft token occupies one slot in the window.
            context_lower_bound = anchor_pos + q_block_offset - (sliding_window - 1)
            mask_context = mask_context & (kv_idx >= context_lower_bound)

        mask_anchor_entry = False
        if anchor_kv_entry:
            is_anchor_entry = (kv_idx >= S) & (kv_idx < S + anchor_entries)
            entry_block_id = kv_idx - S
            mask_anchor_entry = (
                is_anchor_entry
                & (q_block_id == entry_block_id)
                & (anchor_pos > 0)
            )
            if sliding_window is not None:
                entry_lower_bound = (
                    anchor_pos + q_block_offset - (sliding_window - 1)
                )
                mask_anchor_entry = mask_anchor_entry & (
                    (anchor_pos - 1) >= entry_lower_bound
                )

        draft_start = S + anchor_entries
        is_draft = kv_idx >= draft_start
        kv_block_id = (kv_idx - draft_start) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        if sliding_window is not None:
            kv_block_offset = (kv_idx - draft_start) % block_size
            draft_forward_reach = (
                q_block_offset
                if sliding_draft_causal
                else q_block_offset + sliding_window
            )
            mask_draft = mask_draft & (
                (kv_block_offset >= q_block_offset - (sliding_window - 1))
                & (kv_block_offset <= draft_forward_reach)
            )

        is_sink = num_sinks > 0 and kv_idx >= base_kv_len
        is_valid_block = block_keep_mask[b, safe_q_block_id]
        in_bounds = q_block_id < N
        return (
            mask_context | mask_draft | mask_anchor_entry | is_sink
        ) & is_valid_block & in_bounds

    Q_LEN = N * block_size
    KV_LEN = S + anchor_entries + N * block_size + num_sinks

    kwargs = {}
    if flex_block_size is not None:
        kwargs["BLOCK_SIZE"] = flex_block_size
    return create_block_mask(
        dflash_mask_mod,
        B=B,
        H=None,
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        device=device,
        **kwargs,
    )


class OnlineDFlashModel(nn.Module):
    """DFlash online training wrapper with DFlash and D-PACE losses."""

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        objective_chunk_blocks: int = 128,
        anchor_policy: str = "random",
        anchor_mining_chunk_candidates: int = 512,
        anchor_mining_head_chunk_blocks: int = 256,
        loss_type: str = "dflash",
        dpace_alpha: float = 0.5,
        selector_loss_alpha: float = 1.0,
        selector_warmup_ratio: float = 0.0,
        selector_ramp_ratio: float = 0.0,
        selector_stop_gradient: bool = False,
        lk_loss_type: Optional[str] = None,
        kl_scale: float = 1.0,
        kl_decay: float = 1.0,
    ):
        super().__init__()
        if loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type={loss_type!r}; must be one of {sorted(_VALID_LOSS_TYPES)}"
            )
        if not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError(f"dpace_alpha must be in [0, 1], got {dpace_alpha}")
        if objective_chunk_blocks < 0:
            raise ValueError("objective_chunk_blocks must be >= 0")
        if anchor_policy not in ("random", "mined"):
            raise ValueError(
                f"anchor_policy={anchor_policy!r}; must be 'random' or 'mined'"
            )
        if anchor_mining_chunk_candidates < 1:
            raise ValueError("anchor_mining_chunk_candidates must be >= 1")
        if anchor_mining_head_chunk_blocks < 1:
            raise ValueError("anchor_mining_head_chunk_blocks must be >= 1")
        if selector_loss_alpha < 0:
            raise ValueError("selector_loss_alpha must be >= 0")
        if not 0.0 <= selector_warmup_ratio <= 1.0:
            raise ValueError("selector_warmup_ratio must be in [0, 1]")
        if not 0.0 <= selector_ramp_ratio <= 1.0:
            raise ValueError("selector_ramp_ratio must be in [0, 1]")
        if lk_loss_type not in _VALID_LK_LOSS_TYPES:
            raise ValueError(
                "lk_loss_type must be one of None, 'alpha', 'lambda', or 'tv'"
            )

        self.draft_model = draft_model
        # Sliding-window layers must train against the KV visibility they will
        # see in serving, so this mirrors the served decision read from
        # ``dflash_config.causal`` by the vLLM / vLLM-Ascend draft models.
        self.sliding_draft_causal = bool(
            getattr(
                draft_model,
                "sliding_draft_causal",
                resolve_sliding_draft_causal(getattr(draft_model, "config", None)),
            )
        )
        self.lm_head = target_lm_head
        self.embed_tokens = target_embed_tokens
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.attention_backend = attention_backend
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        self.objective_chunk_blocks = int(objective_chunk_blocks)
        self.anchor_policy = anchor_policy
        self.anchor_mining_chunk_candidates = int(anchor_mining_chunk_candidates)
        self.anchor_mining_head_chunk_blocks = int(anchor_mining_head_chunk_blocks)
        self._mining_stats: Optional[Dict[str, torch.Tensor]] = None
        self._mined_segments: Optional[Dict[str, torch.Tensor]] = None
        self._mtp_fusion_stats: Dict[str, torch.Tensor] = {}
        self.loss_type = loss_type
        self.dpace_alpha = dpace_alpha
        self.selector_loss_alpha = float(selector_loss_alpha)
        self.selector_warmup_ratio = float(selector_warmup_ratio)
        self.selector_ramp_ratio = float(selector_ramp_ratio)
        self.selector_stop_gradient = bool(selector_stop_gradient)
        self.lk_loss_type = lk_loss_type
        self.kl_scale = float(kl_scale)
        self.kl_decay = float(kl_decay)

        candidate_selector = getattr(self.draft_model, "candidate_selector", None)
        self._selector_objective_enabled = (
            candidate_selector is not None and self.selector_loss_alpha > 0
        )
        if (
            candidate_selector is not None
            and not self._selector_objective_enabled
            and isinstance(candidate_selector, nn.Module)
        ):
            # A zero configured weight statically disables selector training.
            # Freezing keeps those parameters out of BF16Optimizer and prevents
            # DDP(find_unused_parameters=False) from waiting for their gradients.
            candidate_selector.requires_grad_(False)

        self._cached_block_mask: Optional[BlockMask] = None
        self._cached_seq_len: Optional[int] = None
        self._cached_bsz: Optional[int] = None

    def _sample_anchor_positions(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
        device: torch.device,
        max_valid_anchors: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample anchors whose clean token and first target are supervised."""

        num_candidates = max(seq_len - 1, 0)
        valid = (loss_mask[:, :num_candidates] > 0.5) & (
            loss_mask[:, 1 : num_candidates + 1] > 0.5
        )
        valid_counts = valid.sum(dim=1)
        if max_valid_anchors is None:
            # Direct model callers may supply an already-device-resident mask.
            # Training strategies pass the CPU-computed value and avoid this
            # synchronizing fallback on CUDA.
            max_valid_anchors = int(valid_counts.max().item())
        width = min(self.num_anchors, max(0, int(max_valid_anchors)))
        if width == 0:
            raise ValueError(
                "DFlash-family training requires two consecutive supervised tokens"
            )

        random_values = torch.rand(valid.shape, device=device)
        random_values.masked_fill_(~valid, 2.0)
        candidates = random_values.argsort(dim=1)[:, :width]
        keep_mask = torch.arange(width, device=device).unsqueeze(
            0
        ) < valid_counts.clamp(max=width).unsqueeze(1)

        sentinel = valid.shape[1]
        anchors = torch.where(
            keep_mask,
            candidates,
            torch.full_like(candidates, sentinel),
        )
        anchors = anchors.sort(dim=1).values
        keep_mask = anchors < sentinel
        return torch.where(keep_mask, anchors, 0), keep_mask

    def _create_position_ids(self, anchor_positions: torch.Tensor) -> torch.Tensor:
        """Create absolute position IDs for parallel draft blocks."""
        bsz, n_blocks = anchor_positions.shape
        device = anchor_positions.device
        offsets = torch.arange(self.block_size, device=device).view(1, 1, -1)
        pos_ids = anchor_positions.unsqueeze(-1) + offsets
        return pos_ids.view(bsz, -1)

    def _create_noise_embed(self, input_ids, anchor_positions, block_keep_mask):
        bsz, seq_len = input_ids.shape
        n = anchor_positions.shape[1]
        bs = self.block_size
        device = input_ids.device

        noise_ids = torch.full(
            (bsz, n * bs), self.mask_token_id, dtype=torch.long, device=device
        )

        block_starts = torch.arange(n, device=device) * bs
        block_starts = block_starts.unsqueeze(0).expand(bsz, -1)

        valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)

        flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
        noise_ids[flat_batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(self.mask_token_id, dtype=torch.long, device=device),
        )

        return self.embed_tokens(noise_ids)

    def _mining_label_shift(self) -> int:
        """Slot ``k`` predicts token ``anchor + k + shift``; the base family
        serves slot 0 as the anchor token itself, so its walk starts one slot
        later than Domino's shifted labels."""
        return 0

    def _correction_warmup_len(self) -> int:
        return int(getattr(self.draft_model, "correction_warmup_len", 0))

    def _mining_proposal_ids(
        self,
        hidden4d: torch.Tensor,
        target_ids: torch.Tensor,
        prev_ids: torch.Tensor,
        warmup_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Argmax proposals for anchor mining; variants with another head
        path override this."""
        del warmup_ids
        if getattr(self.draft_model, "candidate_selector", None) is not None:
            raise ValueError(
                "mined anchors are not yet supported for selector drafts"
            )
        bsz, n_blocks, bs = hidden4d.shape[:3]
        proposals = torch.zeros(
            bsz, n_blocks, bs, dtype=torch.long, device=hidden4d.device
        )
        for b0 in range(0, n_blocks, self.anchor_mining_head_chunk_blocks):
            b1 = min(b0 + self.anchor_mining_head_chunk_blocks, n_blocks)
            rows = hidden4d[:, b0:b1].reshape(bsz, (b1 - b0) * bs, -1)
            logits = self.lm_head(self._head_hidden(rows))
            proposals[:, b0:b1] = logits.reshape(
                bsz, b1 - b0, bs, -1
            ).argmax(dim=-1)
        return proposals

    @torch.no_grad()
    def _mine_anchor_positions(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mine the verification-restart anchor chain (Draft-OPD style).

        Densely scores candidate blocks with the current draft weights, then
        walks the chain of first-mismatch restart positions and even-subsamples
        it to ``num_anchors``. Pads with the sampler's sentinel convention
        (anchor 0, keep False) so downstream stays shape-static.
        """

        bsz, seq_len = input_ids.shape
        device = input_ids.device
        block_size = self.block_size
        shift = self._mining_label_shift()
        first_slot = 1 - shift
        slots = torch.arange(block_size, device=device)

        anchors_rows: List[List[int]] = []
        keep_rows: List[List[bool]] = []
        segment_rows: List[List[int]] = []
        proposal_rows: List[List[List[int]]] = []
        count_total = 0.0
        full_total = 0.0
        mined_any = False
        for b in range(bsz):
            chain: List[int] = []
            steps: List[int] = []
            full_accepts = 0
            # Span bookkeeping on CPU: one small transfer, and the int64
            # diff/nonzero stays off the accelerator's metadata path.
            spans = _supervised_spans((loss_mask[b] > 0.5).cpu())
            if not spans:
                # Sample without supervised tokens trains no anchors — the
                # random sampler tolerates the same; only an entirely empty
                # batch is fatal.
                anchors_rows.append([0] * self.num_anchors)
                keep_rows.append([False] * self.num_anchors)
                segment_rows.append([0] * self.num_anchors)
                proposal_rows.append(
                    [[0] * block_size for _ in range(self.num_anchors)]
                )
                continue
            # Serving anchors each turn's first block at the turn's first
            # token (the prefill-sampled token feeds the anchor row), never
            # at the preceding context token — so the chain starts at the
            # span itself and the turn's first token is an anchor input, not
            # a label, exactly like the random sampler's validity rule.
            start = spans[0][0]
            n_cand = seq_len - start
            stop = torch.zeros(
                n_cand, block_size, dtype=torch.bool, device=device
            )
            anchorable = torch.zeros(n_cand, dtype=torch.bool, device=device)
            proposals_table = torch.zeros(
                n_cand, block_size, dtype=torch.long, device=device
            )
            for c0 in range(0, n_cand, self.anchor_mining_chunk_candidates):
                c1 = min(c0 + self.anchor_mining_chunk_candidates, n_cand)
                cand = torch.arange(start + c0, start + c1, device=device)
                _, _, out_hidden = self._forward_draft_blocks(
                    input_ids=input_ids[b : b + 1],
                    hidden_states=hidden_states[b : b + 1],
                    loss_mask=loss_mask[b : b + 1],
                    anchor_positions=cand.view(1, -1),
                    block_keep_mask=torch.ones(
                        1, c1 - c0, dtype=torch.bool, device=device
                    ),
                    target_last_hidden_states=(
                        None
                        if target_last_hidden_states is None
                        else target_last_hidden_states[b : b + 1]
                    ),
                )
                hidden4d = out_hidden.reshape(1, c1 - c0, block_size, -1)
                label_pos = cand.view(-1, 1) + slots.view(1, -1) + shift
                safe_labels = label_pos.clamp(max=seq_len - 1)
                target_ids = input_ids[b, safe_labels].unsqueeze(0)
                prev_pos = cand.view(-1, 1) + slots.view(1, -1)
                prev_ids = input_ids[
                    b, prev_pos.clamp(max=seq_len - 1)
                ].unsqueeze(0)
                warmup_ids = None
                warmup_len = self._correction_warmup_len()
                if warmup_len > 0:
                    warmup_pos = (
                        cand.view(-1, 1)
                        - warmup_len
                        + torch.arange(warmup_len, device=device).view(1, -1)
                    ).clamp(min=0)
                    warmup_ids = input_ids[b, warmup_pos].unsqueeze(0)
                predicted = self._mining_proposal_ids(
                    hidden4d, target_ids, prev_ids, warmup_ids
                )[0]
                proposals_table[c0:c1] = predicted
                censored = (label_pos >= seq_len) | (
                    loss_mask[b, safe_labels] <= 0.5
                )
                stop_chunk = (predicted != target_ids[0]) | censored
                stop_chunk[:, :first_slot] = False
                stop[c0:c1] = stop_chunk
                anchorable[c0:c1] = ~censored[:, first_slot]

            # One chain per supervised span: each turn restarts with a fresh
            # prefill whose sampled token anchors the first block, and the
            # span limit keeps a fully-accepted block from jumping a short
            # unsupervised gap into the next turn.
            stop_cpu = stop.cpu()
            anchorable_cpu = anchorable.cpu()
            proposals_cpu = proposals_table.cpu()
            for span_start, span_end in spans:
                span_chain, span_full, span_steps = walk_anchor_chain(
                    stop_cpu,
                    anchorable_cpu,
                    span_start,
                    start,
                    shift,
                    limit=span_end - 1,
                )
                chain.extend(span_chain)
                steps.extend(span_steps)
                full_accepts += span_full
            if not chain:
                anchors_rows.append([0] * self.num_anchors)
                keep_rows.append([False] * self.num_anchors)
                segment_rows.append([0] * self.num_anchors)
                proposal_rows.append(
                    [[0] * block_size for _ in range(self.num_anchors)]
                )
                continue
            mined_any = True
            count_total += len(chain)
            full_total += full_accepts
            segs = [
                min(step, block_size - 1) - first_slot + 1 for step in steps
            ]
            props = [
                proposals_cpu[a - start].tolist() for a in chain
            ]
            if len(chain) > self.num_anchors:
                pick = torch.linspace(
                    0, len(chain) - 1, self.num_anchors
                ).round().long()
                idx = pick.tolist()
                chain = [chain[i] for i in idx]
                segs = [segs[i] for i in idx]
                props = [props[i] for i in idx]
            anchors_rows.append(chain + [0] * (self.num_anchors - len(chain)))
            keep_rows.append(
                [True] * len(chain) + [False] * (self.num_anchors - len(chain))
            )
            segment_rows.append(segs + [0] * (self.num_anchors - len(segs)))
            proposal_rows.append(
                props
                + [[0] * block_size for _ in range(self.num_anchors - len(props))]
            )

        if not mined_any:
            raise ValueError(
                "DFlash-family mining requires two consecutive "
                "supervised tokens"
            )
        self._mining_stats = {
            "count": torch.tensor(count_total, device=device),
            "full": torch.tensor(full_total, device=device),
            "samples": torch.tensor(float(bsz), device=device),
        }
        self._mined_segments = {
            "segment_lens": torch.tensor(
                segment_rows, dtype=torch.long, device=device
            ),
            "proposal_ids": torch.tensor(
                proposal_rows, dtype=torch.long, device=device
            ),
        }
        return (
            torch.tensor(anchors_rows, dtype=torch.int64, device=device),
            torch.tensor(keep_rows, dtype=torch.bool, device=device),
        )

    def _dpace_weight(
        self,
        prob: torch.Tensor,
        binary_mask: torch.Tensor,
        binary_mask_b: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute detached D-PACE position weights.

        ``prob`` is the draft probability on the target token at each draft
        position. Invalid positions are treated as multiplicative no-ops inside
        prefix products and excluded from suffix sums; the caller still
        multiplies the returned weights by ``binary_mask`` before reduction.
        """
        smooth = (1.0 - self.dpace_alpha) * prob + self.dpace_alpha
        smooth = torch.where(binary_mask_b, smooth, torch.ones_like(smooth))
        prefix = torch.cumprod(smooth, dim=-1)

        if loss_type == "dpace-cumulative-confidence-only":
            return prefix

        suffix = torch.flip(
            torch.cumsum(torch.flip(prefix * binary_mask, dims=[-1]), dim=-1),
            dims=[-1],
        )

        if loss_type == "dpace":
            return suffix
        if loss_type == "dpace-continuation-value-only":
            return suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)
        raise ValueError(f"unknown D-PACE loss_type {loss_type!r}")

    def _aligned_target_hidden(
        self,
        target_last_hidden_states: torch.Tensor,
        safe_label_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Gather the target state that predicts each block label token.

        The captured final-layer state at position ``i`` predicts token ``i+1``,
        so every label gathered from ``input_ids[label_index]`` is matched with
        the target state at ``label_index - 1``. Shared by the DSpark L1/TV
        objective and Domino's optional L1/TV distillation terms.
        """

        target_pred_indices = (safe_label_indices - 1).clamp(min=0)
        batch_size = target_last_hidden_states.shape[0]
        hidden_size = target_last_hidden_states.shape[-1]
        gather_indices = target_pred_indices.reshape(batch_size, -1, 1).expand(
            -1, -1, hidden_size
        )
        return torch.gather(
            target_last_hidden_states,
            1,
            gather_indices,
        ).reshape(*safe_label_indices.shape, hidden_size)

    def _forward_draft_blocks(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        max_valid_anchors: Optional[int] = None,
        anchor_positions: Optional[torch.Tensor] = None,
        block_keep_mask: Optional[torch.Tensor] = None,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        self._mtp_fusion_stats = {}
        self._mining_stats = None
        self._mined_segments = None
        if anchor_positions is None and block_keep_mask is None:
            if self.anchor_policy == "mined":
                anchor_positions, block_keep_mask = self._mine_anchor_positions(
                    input_ids,
                    hidden_states,
                    loss_mask,
                    target_last_hidden_states=target_last_hidden_states,
                )
            else:
                anchor_positions, block_keep_mask = self._sample_anchor_positions(
                    seq_len,
                    loss_mask,
                    device,
                    max_valid_anchors=max_valid_anchors,
                )
        else:
            if anchor_positions is None or block_keep_mask is None:
                raise ValueError("Replay requires both anchors and block validity")
            if (
                anchor_positions.ndim != 2
                or anchor_positions.shape[0] != bsz
                or block_keep_mask.shape != anchor_positions.shape
                or block_keep_mask.dtype != torch.bool
                or anchor_positions.dtype != torch.int64
            ):
                raise ValueError("Invalid replay anchor shape or dtype")
            if bool(
                (
                    ((anchor_positions < 0) | (anchor_positions >= seq_len))
                    & block_keep_mask
                ).any()
            ):
                raise ValueError("Replay anchor outside the captured input")

        noise_embedding = self._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )

        context_position_ids = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        )
        draft_position_ids = self._create_position_ids(anchor_positions)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        mask_builder = (
            create_dflash_block_mask
            if self.attention_backend == "flex_attention"
            else create_dflash_sdpa_mask
        )
        mask_args = {
            "anchor_positions": anchor_positions,
            "block_keep_mask": block_keep_mask,
            "S": seq_len,
            "block_size": self.block_size,
            "device": device,
            "num_sinks": getattr(self.draft_model, "num_sinks", 0),
            "anchor_kv_entry": bool(
                getattr(self.draft_model, "anchor_kv_entry", None) is not None
            ),
        }
        if (
            self.attention_backend == "flex_attention"
            and flex_attention_backend() == "FLASH"
        ):
            # FLASH requires a minimum of this block size.
            mask_args["flex_block_size"] = (256, 128)
        full_attn_mask = mask_builder(**mask_args)
        layer_sliding_windows = getattr(
            self.draft_model, "layer_sliding_windows", None
        )
        layer_hca_params = getattr(self.draft_model, "layer_hca_params", None)
        if layer_hca_params is not None and layer_sliding_windows is None:
            raise ValueError(
                "compressed_attention layers require per-layer windows; got "
                "layer_sliding_windows=None"
            )
        if layer_sliding_windows is not None:
            dflash_attn_mask = []
            for layer_idx, window in enumerate(layer_sliding_windows):
                if window is None:
                    dflash_attn_mask.append(full_attn_mask)
                    continue
                layer_hca = (
                    layer_hca_params[layer_idx] if layer_hca_params else None
                )
                dflash_attn_mask.append(
                    mask_builder(
                        **mask_args,
                        sliding_window=window,
                        sliding_draft_causal=self.sliding_draft_causal,
                        hca=layer_hca,
                    )
                )
        else:
            sliding_window = self.draft_model.sliding_window
            dflash_attn_mask = full_attn_mask
            if sliding_window is not None:
                dflash_attn_mask = {
                    "full_attention": full_attn_mask,
                    "sliding_attention": mask_builder(
                        **mask_args,
                        sliding_window=sliding_window,
                        sliding_draft_causal=self.sliding_draft_causal,
                    ),
                }

        draft_kwargs = {}
        if getattr(self.draft_model, "mtp_fusion", None) is not None:
            if target_last_hidden_states is None:
                raise ValueError(
                    "this draft uses mtp_fusion, but the batch has no "
                    "target_last_hidden_states"
                )
            draft_kwargs["target_last_hidden_states"] = target_last_hidden_states
        if getattr(self.draft_model, "tkv", False):
            # Frozen target projections rebuild the paired layers' cached K/V
            # from the taps; the draft must not derive its context K/V itself.
            target_kv = getattr(self, "target_kv", None)
            if target_kv is None:
                raise ValueError(
                    "tkv drafts need the frozen target_kv module on the "
                    "training wrapper; model_providers attaches it"
                )
            taps = hidden_states.reshape(
                bsz, seq_len, -1, self.draft_model.target_hidden_size
            )
            draft_kwargs["context_kv"] = target_kv(taps, context_position_ids)
        if self.attention_backend == "flex_attention":
            # DFlash's dynamic short-query batches are training/prefill shaped,
            # not autoregressive decoding.  AUTO may route q_len < 128 to the
            # more restrictive flex-decoding kernel, whose config set can be
            # empty for DFlash's sparse BlockMask.  Force the general Triton
            # Flex Attention kernel for every DFlash-family batch.
            #
            # The "BACKEND" kernel_option only exists on torch >= 2.11, where
            # the inductor lowering sanitizes it out of the generated Triton
            # constexprs.  On older builds (including current torch ROCm wheels)
            # the string leaks into the kernel as a bare identifier and fails to
            # compile (NameError: 'TRITON' is not defined), so we fall back to
            # FORCE_USE_FLEX_ATTENTION, which selects the same kernel and has
            # been supported since torch 2.5.
            if torch.__version__ >= "2.11":
                draft_kwargs["kernel_options"] = {"BACKEND": "TRITON"}
            else:
                draft_kwargs["kernel_options"] = {"FORCE_USE_FLEX_ATTENTION": True}
        output_hidden = self.draft_model(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
            attention_mask=dflash_attn_mask,
            **draft_kwargs,
        )
        fusion = getattr(self.draft_model, "mtp_fusion", None)
        if fusion is not None:
            self._mtp_fusion_stats = dict(fusion.last_stats)
        return anchor_positions, block_keep_mask, output_hidden

    def _selector_chunk_terms(
        self,
        candidate_selector: nn.Module,
        objective_logits: torch.Tensor,
        hidden: torch.Tensor,
        target_ids: torch.Tensor,
        predecessor_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        weight_mask: torch.Tensor,
    ) -> SelectorTerms:
        """Return additive selector terms for one enabled objective chunk.

        The caller gates this helper only on the model-static selector
        configuration, never on the per-step effective selector alpha. During
        warmup the zero-scaled CE term must remain in the autograd graph so DDP
        with ``find_unused_parameters=False`` observes every selector parameter.
        The caller flattens these fields into ``DFlashObjectiveTerms`` to preserve
        ``checkpointed_chunk_reduce``'s flat tuple contract.
        """

        if self.selector_stop_gradient:
            # Isolate only the selector objective. The caller still uses the
            # original tensors for the primary DFlash/D-PACE/LK objective.
            objective_logits = objective_logits.detach()
            hidden = hidden.detach()

        # Match serving exactly: train only against the strict unary top-k.
        # Candidate misses are a backbone/recall failure, not a selector
        # classification example, so they carry no selector gradient.
        unary_logits, candidate_ids = objective_logits.topk(
            candidate_selector.top_k,
            dim=-1,
        )
        target_matches = candidate_ids.eq(target_ids.unsqueeze(-1))
        target_is_candidate = target_matches.any(dim=-1)
        target_candidate_index = target_matches.long().argmax(dim=-1)
        selector_logits = candidate_selector.score_candidates(
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            hidden_states=hidden,
            predecessor_ids=predecessor_ids,
        )
        selector_ce = F.cross_entropy(
            selector_logits.float().reshape(-1, selector_logits.shape[-1]),
            target_candidate_index.reshape(-1),
            reduction="none",
        ).reshape_as(target_ids)
        selector_probability = torch.exp(-selector_ce)
        selector_loss_weights = loss_weights * target_is_candidate.float()
        selector_metric_mask = weight_mask * target_is_candidate.float()
        ce_num = (selector_ce * selector_loss_weights).sum()
        probability_num = (selector_probability.detach() * selector_metric_mask).sum()
        weight_den = selector_loss_weights.sum()
        covered_num = selector_metric_mask.sum()
        with torch.no_grad():
            selected_ids = candidate_ids.gather(
                -1,
                selector_logits.argmax(dim=-1, keepdim=True),
            ).squeeze(-1)
            correct_num = (
                (selected_ids == target_ids).float() * selector_loss_weights
            ).sum()
        return SelectorTerms(
            ce_num=ce_num,
            probability_num=probability_num,
            correct_num=correct_num,
            weight_den=weight_den,
            covered_num=covered_num,
        )

    def _head_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        head_hidden = getattr(self.draft_model, "head_hidden", None)
        if head_hidden is None:
            return hidden
        return head_hidden(hidden)

    def _dflash_objective_chunk_terms(
        self,
        hidden: torch.Tensor,
        target_ids: torch.Tensor,
        weight_mask: torch.Tensor,
        predecessor_ids: torch.Tensor,
    ) -> DFlashObjectiveTerms:
        """Return a flat tuple of additive objective and metric tensors."""

        batch_size, num_blocks, block_size = hidden.shape[:3]
        logits = self.lm_head(
            self._head_hidden(hidden).reshape(
                batch_size, num_blocks * block_size, -1
            )
        ).reshape(batch_size, num_blocks, block_size, -1)
        candidate_selector = getattr(self.draft_model, "candidate_selector", None)
        objective_logits = (
            self.draft_model.transform_unary_logits(logits)
            if candidate_selector is not None
            else logits
        )
        neg_log_q = F.cross_entropy(
            objective_logits.reshape(-1, objective_logits.shape[-1]),
            target_ids.reshape(-1),
            reduction="none",
        ).reshape_as(target_ids)

        target_probability = torch.exp(-neg_log_q)
        loss_weights = weight_mask
        if self.loss_type == "dflash":
            if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
                positions = torch.arange(
                    self.block_size,
                    device=hidden.device,
                ).view(1, 1, -1)
                decay_weights = torch.exp(
                    -(positions - 1).clamp(min=0).float() / self.loss_decay_gamma
                )
                loss_weights = loss_weights * decay_weights
            loss_den = loss_weights.sum()
        elif self.loss_type in _DPACE_LOSS_TYPES:
            with torch.no_grad():
                dpace_weights = self._dpace_weight(
                    target_probability.detach(),
                    weight_mask,
                    weight_mask > 0,
                    self.loss_type,
                )
            loss_weights = weight_mask * dpace_weights
            loss_den = loss_weights.sum()
        else:  # defensive: __init__ validates the configured loss type.
            raise ValueError(f"unknown loss_type {self.loss_type!r}")

        ce_loss_num = (neg_log_q * loss_weights).sum()
        if self.lk_loss_type in {"lambda", "tv"}:
            tv_loss_num = ((1.0 - target_probability) * loss_weights).sum()
        else:
            tv_loss_num = ce_loss_num.new_zeros(())
        target_probability_num = (target_probability.detach() * weight_mask).sum()

        selector_terms = SelectorTerms.zeros(ce_loss_num)
        if self._selector_objective_enabled:
            selector_terms = self._selector_chunk_terms(
                candidate_selector=candidate_selector,
                objective_logits=objective_logits,
                hidden=hidden,
                target_ids=target_ids,
                predecessor_ids=predecessor_ids,
                loss_weights=loss_weights,
                weight_mask=weight_mask,
            )

        with torch.no_grad():
            predicted_ids = objective_logits.argmax(dim=-1)
            correct_num = (
                ((predicted_ids == target_ids) & (weight_mask > 0.5)).sum().float()
            )
            accuracy_den = weight_mask.sum()
        return DFlashObjectiveTerms(
            ce_loss_num=ce_loss_num,
            tv_loss_num=tv_loss_num,
            loss_den=loss_den,
            target_probability_num=target_probability_num,
            correct_num=correct_num,
            accuracy_den=accuracy_den,
            selector_ce_num=selector_terms.ce_num,
            selector_probability_num=selector_terms.probability_num,
            selector_correct_num=selector_terms.correct_num,
            selector_weight_den=selector_terms.weight_den,
            selector_covered_num=selector_terms.covered_num,
        )

    def _compose_token_objective(
        self,
        ce_num: torch.Tensor,
        tv_num: torch.Tensor,
        probability_num: torch.Tensor,
        probability_den: torch.Tensor,
    ) -> torch.Tensor:
        """Compose a hard-target CE/TV/LK numerator after chunk reduction."""

        if self.lk_loss_type is None or self.lk_loss_type == "alpha":
            # With a one-hot target distribution, LK-alpha is exactly NLL/CE.
            return ce_num
        if self.lk_loss_type == "tv":
            return tv_num
        if self.lk_loss_type == "lambda":
            acceptance = probability_num / probability_den.clamp_min(1.0)
            kl_weight = self.kl_scale * torch.exp(-self.kl_decay * acceptance.detach())
            return kl_weight * ce_num + (1.0 - kl_weight) * tv_num
        raise ValueError(f"unknown lk_loss_type {self.lk_loss_type!r}")

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        max_valid_anchors: Optional[int] = None,
        selector_loss_alpha: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Parallel block-wise training forward pass; returns
        (loss, accuracy, metrics) — same shape as Domino's forward."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            max_valid_anchors=max_valid_anchors,
        )

        # --- Labels: same-position prediction (position k predicts token anchor+k) ---
        label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )
        predecessor_ids = torch.cat(
            [target_ids[:, :, :1], target_ids[:, :, :-1]],
            dim=-1,
        )

        # --- Weight mask: block validity * bounds * exclude anchor (pos 0) * loss_mask ---
        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()

        pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
        weight_mask = weight_mask * (pos_in_block > 0).float()

        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        hidden_4d = output_hidden.reshape(
            bsz,
            anchor_positions.shape[1],
            self.block_size,
            -1,
        )
        (
            ce_loss_num,
            tv_loss_num,
            loss_den,
            target_probability_num,
            correct_num,
            accuracy_denom,
            selector_ce_num,
            selector_probability_num,
            selector_correct_num,
            selector_weight_den,
            selector_covered_num,
        ) = checkpointed_chunk_reduce(
            self._dflash_objective_chunk_terms,
            hidden_4d,
            target_ids,
            weight_mask,
            predecessor_ids,
            chunk_size=self.objective_chunk_blocks,
            dim=1,
        )
        loss_num = self._compose_token_objective(
            ce_loss_num,
            tv_loss_num,
            target_probability_num,
            accuracy_denom,
        )
        effective_selector_alpha = (
            self.selector_loss_alpha
            if selector_loss_alpha is None
            else float(selector_loss_alpha)
        )
        if effective_selector_alpha < 0:
            raise ValueError("selector_loss_alpha must be >= 0")
        selector_loss_num = loss_num.new_zeros(())
        has_selector_objective = self._selector_objective_enabled
        if has_selector_objective:
            # The selector is a categorical distribution over the serving
            # top-k. Keep its proper, calibrated CE independent of the base
            # model's optional LK/TV composition.
            selector_loss_num = selector_ce_num
            loss_num = loss_num + effective_selector_alpha * selector_loss_num

        loss_denominator = loss_den
        ratio_metrics = {
            "acc": (correct_num.detach(), accuracy_denom.detach()),
            "target_probability": (
                target_probability_num.detach(),
                accuracy_denom.detach(),
            ),
        }
        if self._mining_stats is not None:
            ratio_metrics["mined_anchor_count"] = (
                self._mining_stats["count"],
                self._mining_stats["samples"],
            )
            ratio_metrics["mined_full_accept"] = (
                self._mining_stats["full"],
                self._mining_stats["count"].clamp_min(1.0),
            )
        if has_selector_objective:
            ratio_metrics.update(
                {
                    "selector_loss": (
                        selector_loss_num.detach(),
                        selector_weight_den.detach(),
                    ),
                    "selector_accuracy": (
                        selector_correct_num.detach(),
                        selector_weight_den.detach(),
                    ),
                    "selector_coverage": (
                        selector_covered_num.detach(),
                        accuracy_denom.detach(),
                    ),
                    "selector_target_probability": (
                        selector_probability_num.detach(),
                        selector_covered_num.detach(),
                    ),
                }
            )
        metrics: Dict[str, object] = {
            "accuracy_denom": accuracy_denom.detach(),
            "ratio_metrics": ratio_metrics,
        }
        if has_selector_objective:
            metrics["selector_loss_alpha"] = effective_selector_alpha
        # Reduce all chunks before flooring the denominator so the result does
        # not depend on how many chunks happen to contain no effective weight.
        denominator_floor = torch.finfo(loss_denominator.dtype).tiny
        loss = loss_num / loss_denominator.clamp_min(denominator_floor)
        metrics["loss_terms"] = (loss_num, loss_denominator.detach())
        accuracy = correct_num / accuracy_denom
        return loss, accuracy, metrics


class OnlineDominoModel(OnlineDFlashModel):
    """Domino online training wrapper over DFlash block-parallel components."""

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        objective_chunk_blocks: int = 128,
        anchor_policy: str = "random",
        anchor_mining_chunk_candidates: int = 512,
        anchor_mining_head_chunk_blocks: int = 256,
        mined_loss_variant: str = "plain",
        mined_rejected_decay: float = 0.8,
        mined_rejected_weight: float = 1.0,
        mined_rejected_max_offsets: int = 0,
        mined_opd_row_chunk: int = 2048,
        shift_label: bool = False,
        ce_loss_alpha: float = 1.0,
        l1_loss_alpha: float = 0.0,
        base_tv_loss: bool = False,
        final_tv_loss: bool = True,
    ):
        super().__init__(
            draft_model=draft_model,
            target_lm_head=target_lm_head,
            target_embed_tokens=target_embed_tokens,
            mask_token_id=mask_token_id,
            block_size=block_size,
            attention_backend=attention_backend,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            objective_chunk_blocks=objective_chunk_blocks,
            anchor_policy=anchor_policy,
            anchor_mining_chunk_candidates=anchor_mining_chunk_candidates,
            anchor_mining_head_chunk_blocks=anchor_mining_head_chunk_blocks,
            loss_type="dflash",
        )
        if ce_loss_alpha < 0:
            raise ValueError("domino ce_loss_alpha must be >= 0")
        if l1_loss_alpha < 0:
            raise ValueError("domino l1_loss_alpha must be >= 0")
        if mined_loss_variant not in ("plain", "opd"):
            raise ValueError(
                f"mined_loss_variant={mined_loss_variant!r}; must be 'plain' "
                "or 'opd'"
            )
        if not 0.0 < mined_rejected_decay <= 1.0:
            raise ValueError("mined_rejected_decay must be in (0, 1]")
        if mined_rejected_weight < 0:
            raise ValueError("mined_rejected_weight must be >= 0")
        if mined_opd_row_chunk < 1:
            raise ValueError("mined_opd_row_chunk must be >= 1")
        if mined_rejected_max_offsets < 0:
            raise ValueError("mined_rejected_max_offsets must be >= 0")
        if mined_loss_variant == "opd" and anchor_policy != "mined":
            raise ValueError(
                "mined_loss_variant='opd' requires anchor_policy='mined'"
            )
        self.shift_label = shift_label
        self.mined_loss_variant = mined_loss_variant
        self.mined_rejected_decay = float(mined_rejected_decay)
        self.mined_rejected_weight = float(mined_rejected_weight)
        self.mined_rejected_max_offsets = int(mined_rejected_max_offsets)
        self.mined_opd_row_chunk = int(mined_opd_row_chunk)
        self.domino_ce_loss_alpha = float(ce_loss_alpha)
        self.domino_l1_loss_alpha = float(l1_loss_alpha)
        self.domino_base_tv_loss = bool(base_tv_loss)
        self.domino_final_tv_loss = bool(final_tv_loss)
        self._use_fused_domino_ce = (
            os.environ.get("SPECFORGE_DOMINO_TRITON_CE", "1") == "1"
        )

    def _build_domino_head_inputs(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        target_ids: torch.Tensor,
        output_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz, n, bs = target_ids.shape
        hidden4d = output_hidden.reshape(bsz, n, bs, output_hidden.shape[-1])

        prev_ids = target_ids
        if self.shift_label:
            prev_offsets = torch.arange(
                0, self.block_size, device=input_ids.device
            ).view(1, 1, -1)
            prev_indices = (anchor_positions.unsqueeze(-1) + prev_offsets).clamp(
                max=input_ids.size(1) - 1
            )
            prev_ids = torch.gather(
                input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
                2,
                prev_indices,
            )

        warmup_ids = None
        warmup_len = self._correction_warmup_len()
        if warmup_len > 0:
            # Committed tokens left of each anchor; the clamp duplicates the
            # sequence-start token, matching serving's ring still filling.
            warmup_offsets = torch.arange(
                -warmup_len, 0, device=input_ids.device
            ).view(1, 1, -1)
            warmup_indices = (
                anchor_positions.unsqueeze(-1) + warmup_offsets
            ).clamp(min=0)
            warmup_ids = torch.gather(
                input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
                2,
                warmup_indices,
            )

        return hidden4d, prev_ids, warmup_ids

    def _mining_label_shift(self) -> int:
        return int(bool(self.shift_label))

    def _mining_proposal_ids(
        self,
        hidden4d: torch.Tensor,
        target_ids: torch.Tensor,
        prev_ids: torch.Tensor,
        warmup_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Mirror the serving head path: base logits plus the GRU correction
        conditioned on the previous token, composed per ``apply_logits_head``."""
        bsz, n_blocks, bs = hidden4d.shape[:3]
        head_token_ids = prev_ids if self.shift_label else target_ids
        proposals = torch.zeros(
            bsz, n_blocks, bs, dtype=torch.long, device=hidden4d.device
        )
        for b0 in range(0, n_blocks, self.anchor_mining_head_chunk_blocks):
            b1 = min(b0 + self.anchor_mining_head_chunk_blocks, n_blocks)
            rows = hidden4d[:, b0:b1]
            base_logits = self.lm_head(
                self._head_hidden(rows.reshape(bsz, (b1 - b0) * bs, -1))
            ).reshape(bsz, b1 - b0, bs, -1)
            final_logits = self.draft_model.apply_logits_head(
                base_logits,
                prev_token_embeddings=self.embed_tokens(
                    head_token_ids[:, b0:b1]
                ),
                warmup_embeddings=(
                    self.embed_tokens(warmup_ids[:, b0:b1])
                    if warmup_ids is not None
                    else None
                ),
                hidden_states=rows,
                lm_head=self.lm_head,
            )
            proposals[:, b0:b1] = final_logits.argmax(dim=-1)
        return proposals

    def _domino_objective_chunk_terms(
        self,
        hidden: torch.Tensor,
        prev_ids: torch.Tensor,
        warmup_ids: Optional[torch.Tensor],
        target_ids: torch.Tensor,
        weight_mask: torch.Tensor,
        eval_weight_mask: torch.Tensor,
        aligned_target_hidden: Optional[torch.Tensor] = None,
        rejected_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Return additive Domino loss and telemetry terms for one block slice."""
        from specforge.core.domino_loss import domino_weighted_cross_entropy

        batch_size, num_blocks, block_size = hidden.shape[:3]
        base_logits = self.lm_head(
            self._head_hidden(hidden).reshape(
                batch_size, num_blocks * block_size, -1
            )
        ).reshape(batch_size, num_blocks, block_size, -1)
        head_token_ids = prev_ids if self.shift_label else target_ids
        head_token_embeddings = self.embed_tokens(head_token_ids)
        warmup_embeddings = None
        if warmup_ids is not None:
            warmup_embeddings = self.embed_tokens(warmup_ids)
        correction_logits = self.draft_model.compute_correction_logits(
            hidden_states=hidden,
            prev_token_embeddings=head_token_embeddings,
            warmup_embeddings=warmup_embeddings,
            lm_head=self.lm_head,
        )
        final_num, base_num, predicted_ids, base_predicted_ids = (
            domino_weighted_cross_entropy(
                base_logits.reshape(-1, base_logits.shape[-1]),
                correction_logits.reshape(-1, correction_logits.shape[-1]),
                target_ids.reshape(-1),
                weight_mask.reshape(-1),
                block_size=block_size,
                suffix_start=self.draft_model.suffix_start,
                use_fused=self._use_fused_domino_ce and base_logits.is_cuda,
            )
        )
        loss_den = weight_mask.sum()
        base_l1_num, final_l1_num = self._domino_l1_numerators(
            base_logits=base_logits,
            correction_logits=correction_logits,
            aligned_target_hidden=aligned_target_hidden,
            weight_mask=weight_mask,
        )

        with torch.no_grad():
            predicted_ids = predicted_ids.reshape_as(target_ids)
            base_predicted_ids = base_predicted_ids.reshape_as(target_ids)
            binary_accuracy_mask = eval_weight_mask > 0.5
            correct_num = (
                ((predicted_ids == target_ids) & binary_accuracy_mask).sum().float()
            )
            base_correct_num = (
                ((base_predicted_ids == target_ids) & binary_accuracy_mask)
                .sum()
                .float()
            )
            accuracy_den = eval_weight_mask.sum()

            valid_mask = eval_weight_mask > 0
            accepted = compute_accept_len(predicted_ids, target_ids, valid_mask)
            base_accepted = compute_accept_len(
                base_predicted_ids,
                target_ids,
                valid_mask,
            )
            valid_blocks = valid_mask.any(dim=-1).float()
            accept_num = ((accepted + 1.0) * valid_blocks).sum()
            base_accept_num = ((base_accepted + 1.0) * valid_blocks).sum()
            accept_den = valid_blocks.sum()

        acc_kl_num = base_logits.new_zeros((), dtype=torch.float32)
        acc_kl_den = base_logits.new_zeros((), dtype=torch.float32)
        rej_kl_num = base_logits.new_zeros((), dtype=torch.float32)
        rej_kl_den = base_logits.new_zeros((), dtype=torch.float32)
        if rejected_mask is not None:
            acc_kl_num, acc_kl_den, rej_kl_num, rej_kl_den = (
                self._domino_opd_terms(
                    base_logits=base_logits,
                    correction_logits=correction_logits,
                    weight_mask=weight_mask,
                    rejected_mask=rejected_mask,
                    aligned_target_hidden=aligned_target_hidden,
                )
            )

        return (
            final_num,
            base_num,
            base_l1_num,
            final_l1_num,
            loss_den,
            correct_num,
            base_correct_num,
            accuracy_den,
            accept_num,
            base_accept_num,
            accept_den,
            acc_kl_num,
            acc_kl_den,
            rej_kl_num,
            rej_kl_den,
        )

    def _domino_opd_terms(
        self,
        base_logits: torch.Tensor,
        correction_logits: torch.Tensor,
        weight_mask: torch.Tensor,
        rejected_mask: torch.Tensor,
        aligned_target_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draft-OPD paper objective (Eq. 10-12) on the serving path.

        Accepted stream: full-vocab forward KL(p_teacher || q_final) over the
        gated committed positions. Rejected stream: full-vocab reverse
        KL(q_final || p_teacher) on the suffix past each cycle's stop,
        weighted ``mined_rejected_decay ** (offset - 1)``. The teacher
        distribution is frozen; both streams read the corrected (base +
        GRU) logits, which is what serving proposes with.
        """

        if aligned_target_hidden is None:
            raise ValueError(
                "the opd loss requires aligned target hidden states"
            )
        suffix_start = self.draft_model.suffix_start
        composed = torch.cat(
            [
                base_logits[:, :, :suffix_start, :],
                base_logits[:, :, suffix_start:, :] + correction_logits,
            ],
            dim=2,
        )

        def _kl_rows(student_rows, teacher_hidden_rows):
            group = self.mined_opd_row_chunk
            for g0 in range(0, student_rows.shape[0], group):
                g1 = min(g0 + group, student_rows.shape[0])
                logq = torch.log_softmax(student_rows[g0:g1].float(), dim=-1)
                with torch.no_grad():
                    teacher_logits = self.lm_head(
                        teacher_hidden_rows[g0:g1]
                    ).float()
                logp = torch.log_softmax(teacher_logits, dim=-1)
                yield logq, logp, g0, g1

        acc_rows = weight_mask > 0
        acc_num = base_logits.new_zeros((), dtype=torch.float32)
        acc_weights = weight_mask[acc_rows].float()
        student = composed[acc_rows]
        teacher_hidden = aligned_target_hidden[acc_rows]
        for logq, logp, g0, g1 in _kl_rows(student, teacher_hidden):
            p = logp.exp()
            kl = (p * (logp - logq)).sum(dim=-1)
            acc_num = acc_num + (kl * acc_weights[g0:g1]).sum()
        acc_den = acc_weights.sum()

        rej_rows = rejected_mask > 0
        rej_num = base_logits.new_zeros((), dtype=torch.float32)
        rej_den = base_logits.new_zeros((), dtype=torch.float32)
        if bool(rej_rows.any()):
            shift = self._mining_label_shift()
            slots = torch.arange(
                composed.shape[2], device=composed.device
            ).view(1, 1, -1)
            offsets = (slots.expand_as(rej_rows)[rej_rows].float() + shift - 1).clamp(min=0)
            weights = torch.pow(self.mined_rejected_decay, offsets)
            student = composed[rej_rows]
            teacher_hidden = aligned_target_hidden[rej_rows]
            for logq, logp, g0, g1 in _kl_rows(student, teacher_hidden):
                q = logq.exp()
                kl = (q * (logq - logp)).sum(dim=-1)
                rej_num = rej_num + (kl * weights[g0:g1]).sum()
            rej_den = weights.sum()
        return acc_num, acc_den, rej_num, rej_den

    def _domino_l1_numerators(
        self,
        *,
        base_logits: torch.Tensor,
        correction_logits: torch.Tensor,
        aligned_target_hidden: Optional[torch.Tensor],
        weight_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Weighted L1 (2x total variation) numerators for one block slice.

        ``L1 = sum_v |p_draft - p_teacher|`` matches DSpark's ``l1_per_token``;
        the teacher distribution is the frozen target head applied to the
        captured final-layer state and never carries gradient. ``None``
        ``aligned_target_hidden`` (L1 disabled, or a slice without teacher
        data) yields zero terms so the caller can stay branch-free.
        """

        zero = base_logits.new_zeros(())
        if aligned_target_hidden is None:
            return zero, zero
        if not (self.domino_base_tv_loss or self.domino_final_tv_loss):
            return zero, zero

        batch_size, num_blocks, block_size = base_logits.shape[:3]
        hidden_size = aligned_target_hidden.shape[-1]
        with torch.no_grad():
            teacher_logits = self.lm_head(
                aligned_target_hidden.reshape(
                    batch_size,
                    num_blocks * block_size,
                    hidden_size,
                )
            ).reshape_as(base_logits)
            teacher_probabilities = torch.softmax(teacher_logits.float(), dim=-1)

        base_l1_num = zero
        final_l1_num = zero
        if self.domino_base_tv_loss:
            base_probabilities = torch.softmax(base_logits.float(), dim=-1)
            base_l1_num = (
                (base_probabilities - teacher_probabilities).abs().sum(dim=-1)
                * weight_mask
            ).sum()
        if self.domino_final_tv_loss:
            suffix_start = self.draft_model.suffix_start
            final_logits = torch.cat(
                [
                    base_logits[:, :, :suffix_start, :],
                    base_logits[:, :, suffix_start:, :] + correction_logits,
                ],
                dim=2,
            )
            final_probabilities = torch.softmax(final_logits.float(), dim=-1)
            final_l1_num = (
                (final_probabilities - teacher_probabilities).abs().sum(dim=-1)
                * weight_mask
            ).sum()
        return base_l1_num, final_l1_num

    def _domino_path_objective(
        self,
        ce_loss: torch.Tensor,
        l1_loss: torch.Tensor,
        *,
        tv_loss: bool,
    ) -> torch.Tensor:
        """Compose one Domino path: plain CE, or the weighted CE + L1 mix.

        The alphas describe how CE and L1(TV) are mixed when the path's TV term
        is active. A path whose toggle is off (or a run with L1 disabled
        entirely) trains with its unweighted CE, so the alphas can never
        rescale a CE-only objective: ``domino_ce_loss_alpha=0.1`` with the base
        TV toggle off still gives the base path weight 1.
        """

        if not tv_loss or self.domino_l1_loss_alpha <= 0.0:
            return ce_loss
        return self.domino_ce_loss_alpha * ce_loss + self.domino_l1_loss_alpha * l1_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
        lambda_base: float = 0.0,
        max_valid_anchors: Optional[int] = None,
    ):
        """Parallel Domino training forward pass."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            max_valid_anchors=max_valid_anchors,
            target_last_hidden_states=target_last_hidden_states,
        )

        label_start = 1 if self.shift_label else 0
        label_offsets = torch.arange(
            label_start, label_start + self.block_size, device=device
        ).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < seq_len
        safe_target_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_target_indices,
        )

        bsz, n, bs = target_ids.shape
        hidden4d, prev_ids, warmup_ids = self._build_domino_head_inputs(
            input_ids=input_ids,
            anchor_positions=anchor_positions,
            target_ids=target_ids,
            output_hidden=output_hidden,
        )
        opd = self.mined_loss_variant == "opd" and self._mined_segments is not None
        if opd and self._correction_warmup_len() > 0:
            # opd conditions the GRU on the mined walk's accepted proposals;
            # the pre-anchor committed stream under that policy is a different
            # reconstruction than the plain gather used here. Surface instead
            # of silently feeding the ground-truth stream.
            raise ValueError(
                "correction_warmup_len > 0 is not supported with "
                "mined_loss_variant='opd'"
            )
        if opd and self.shift_label:
            prev_ids = _apply_mined_prev_override(
                prev_ids,
                self._mined_segments["proposal_ids"],
                self._mined_segments["segment_lens"],
            )
        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()

        if not self.shift_label:
            pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
            weight_mask = weight_mask * (pos_in_block > 0).float()

        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_target_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        eval_weight_mask = weight_mask.clone()

        rejected_mask = None
        if opd:
            # Draft-OPD accepted stream: hard gate to the cycle's committed
            # prefix (accepted proposals plus the recovery token) replaces
            # the soft slot decay; telemetry above stays un-gated.
            weight_mask = weight_mask * _mined_segment_gate(
                self._mined_segments["segment_lens"], self.block_size
            )
            slots = torch.arange(self.block_size, device=device)
            shift = self._mining_label_shift()
            suffix_start = (
                self._mined_segments["segment_lens"] - shift
            ).clamp(min=0)
            suffix = slots.view(1, 1, -1) >= suffix_start.unsqueeze(-1)
            if self.mined_rejected_max_offsets > 0:
                suffix = suffix & (
                    slots.view(1, 1, -1)
                    < (suffix_start + self.mined_rejected_max_offsets).unsqueeze(-1)
                )
            rejected = (
                self._mined_segments["segment_lens"]
                < (self.block_size - shift)
            ).unsqueeze(-1)
            rejected_mask = (
                (suffix & rejected).float()
                * block_keep_mask.unsqueeze(-1).float()
                * (eval_weight_mask > 0).float()
            )

        if (
            self.loss_decay_gamma is not None
            and self.loss_decay_gamma > 0
            and not opd
        ):
            k = torch.arange(self.block_size, device=device).view(1, 1, -1)
            offset = 0 if self.shift_label else 1
            decay_weights = torch.exp(
                -(k - offset).clamp(min=0).float() / self.loss_decay_gamma
            )
            weight_mask = weight_mask * decay_weights

        wants_l1 = self.domino_l1_loss_alpha > 0 and (
            self.domino_base_tv_loss or self.domino_final_tv_loss
        )
        if opd:
            if target_last_hidden_states is None:
                raise ValueError(
                    "mined_loss_variant='opd' requires the captured final-layer"
                    " target_last_hidden_states as the frozen teacher"
                )
            wants_l1 = True
        aligned_target_hidden = None
        if wants_l1:
            if target_last_hidden_states is None:
                raise ValueError(
                    "Domino L1/TV loss requires target_last_hidden_states"
                )
            aligned_target_hidden = self._aligned_target_hidden(
                target_last_hidden_states,
                safe_target_indices,
            )

        (
            final_num,
            base_num,
            base_l1_num,
            final_l1_num,
            loss_den,
            correct_num,
            base_correct_num,
            accuracy_denom,
            accept_num,
            base_accept_num,
            accept_den,
            acc_kl_num,
            acc_kl_den,
            rej_kl_num,
            rej_kl_den,
        ) = checkpointed_chunk_reduce(
            self._domino_objective_chunk_terms,
            hidden4d,
            prev_ids,
            warmup_ids,
            target_ids,
            weight_mask,
            eval_weight_mask,
            aligned_target_hidden,
            rejected_mask,
            chunk_size=self.objective_chunk_blocks,
            dim=1,
        )

        valid_token_count = loss_den + 1e-6
        final_loss = final_num / valid_token_count
        base_loss = base_num / valid_token_count
        final_l1_loss = final_l1_num / valid_token_count
        base_l1_loss = base_l1_num / valid_token_count

        # CE and L1(TV) mix independently per path: a path with its TV term
        # active contributes ce_alpha * CE + l1_alpha * L1, while a path with
        # the toggle off keeps its unweighted CE, because the alphas describe
        # that CE/TV mix rather than a global CE scale. lambda_base keeps
        # blending the corrected path against the base path exactly as before.
        base_objective = self._domino_path_objective(
            base_loss,
            base_l1_loss,
            tv_loss=self.domino_base_tv_loss,
        )
        final_objective = self._domino_path_objective(
            final_loss,
            final_l1_loss,
            tv_loss=self.domino_final_tv_loss,
        )

        if opd:
            # Draft-OPD paper Eq. 13 on the serving (corrected) path only:
            # the lambda_base curriculum and the CE/TV path mixing are
            # training-time scaffolds for random init and stay out of the
            # objective here (they remain visible as telemetry above).
            lam_rej = self.mined_rejected_weight
            acc_kl = acc_kl_num / acc_kl_den.clamp_min(1e-6)
            rej_kl = torch.where(
                rej_kl_den > 0,
                rej_kl_num / rej_kl_den.clamp_min(1e-6),
                rej_kl_num.new_zeros(()),
            )
            loss = (acc_kl + lam_rej * rej_kl) / (1.0 + lam_rej)
        else:
            loss = (
                (1.0 - lambda_base) * final_objective
                + lambda_base * base_objective
            )
        accuracy = correct_num / (accuracy_denom + 1e-6)
        metrics = {
            "final_loss": final_loss.detach(),
            "base_loss": base_loss.detach(),
            "final_l1_loss": final_l1_loss.detach(),
            "base_l1_loss": base_l1_loss.detach(),
            "base_accuracy": (base_correct_num / (accuracy_denom + 1e-6)).detach(),
            "accept_len": (accept_num / (accept_den + 1e-6)).detach(),
            "base_accept_len": (base_accept_num / (accept_den + 1e-6)).detach(),
            # Telemetry does not participate in the objective. Keeping this as
            # a host scalar avoids a tiny H2D copy that otherwise synchronizes
            # the whole forward stream once per micro-step.
            "lambda_base": float(lambda_base),
            "accuracy_denom": accuracy_denom.detach(),
            # The denominator every loss branch above divided by; under
            # ``training.global_loss_denominator`` the strategy pairs it with
            # the loss so the trainer can weight ranks by token count. Under
            # opd this equals the accepted-stream denominator (both are the
            # gated weight_mask sum).
            "loss_denominator": valid_token_count.detach(),
        }
        if self._mining_stats is not None:
            metrics["ratio_metrics"] = {
                "mined_anchor_count": (
                    self._mining_stats["count"],
                    self._mining_stats["samples"],
                ),
                "mined_full_accept": (
                    self._mining_stats["full"],
                    self._mining_stats["count"].clamp_min(1.0),
                ),
            }
            if opd:
                metrics["ratio_metrics"]["mined_acc_kl"] = (
                    acc_kl_num.detach(),
                    acc_kl_den.detach().clamp_min(1e-6),
                )
                metrics["ratio_metrics"]["mined_rej_kl"] = (
                    rej_kl_num.detach(),
                    rej_kl_den.detach().clamp_min(1e-6),
                )

        if self._mtp_fusion_stats:
            metrics.update(self._mtp_fusion_stats)
        return loss, accuracy, metrics


class OnlineDSparkModel(OnlineDFlashModel):
    """DSpark online training wrapper over DFlash block-parallel components."""

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        dspark_ce_loss_alpha: float = 0.1,
        dspark_l1_loss_alpha: float = 0.9,
        dspark_confidence_head_alpha: float = 1.0,
        objective_chunk_blocks: int = 128,
    ):
        super().__init__(
            draft_model=draft_model,
            target_lm_head=target_lm_head,
            target_embed_tokens=target_embed_tokens,
            mask_token_id=mask_token_id,
            block_size=block_size,
            attention_backend=attention_backend,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            objective_chunk_blocks=objective_chunk_blocks,
            loss_type="dflash",
        )
        if dspark_ce_loss_alpha < 0:
            raise ValueError("dspark_ce_loss_alpha must be >= 0")
        if dspark_l1_loss_alpha < 0:
            raise ValueError("dspark_l1_loss_alpha must be >= 0")
        if dspark_confidence_head_alpha < 0:
            raise ValueError("dspark_confidence_head_alpha must be >= 0")
        self.loss_type = "dspark"
        self.dspark_ce_loss_alpha = float(dspark_ce_loss_alpha)
        self.dspark_l1_loss_alpha = float(dspark_l1_loss_alpha)
        self.dspark_confidence_head_alpha = float(dspark_confidence_head_alpha)

    def _build_dspark_labels_and_mask(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = input_ids.shape[1]
        device = input_ids.device
        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(
            1, 1, -1
        )
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )

        target_valid = label_indices < seq_len
        target_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, label_indices.size(1), -1),
            2,
            safe_label_indices,
        )
        eval_mask = target_valid & (target_loss_mask > 0.5)
        eval_mask = eval_mask & block_keep_mask.unsqueeze(-1)
        eval_mask = eval_mask.to(torch.int32).cumprod(dim=-1).bool()
        return target_ids, eval_mask, safe_label_indices

    def _dspark_loss_weight_mask(
        self,
        eval_mask: torch.Tensor,
    ) -> torch.Tensor:
        loss_weight_mask = eval_mask.to(torch.float32)
        if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
            positions = torch.arange(self.block_size, device=eval_mask.device).view(
                1, 1, -1
            )
            decay_weights = torch.exp(-positions.float() / float(self.loss_decay_gamma))
            loss_weight_mask = loss_weight_mask * decay_weights
        return loss_weight_mask

    def _dspark_objective_chunk_terms(
        self,
        hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
        target_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        eval_mask: torch.Tensor,
        aligned_target_hidden: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        """Return additive loss and telemetry numerators for one block slice."""

        batch_size, num_blocks, block_size = hidden.shape[:3]
        base_logits = self.lm_head(
            self._head_hidden(hidden).reshape(
                batch_size, num_blocks * block_size, -1
            )
        ).reshape(batch_size, num_blocks, block_size, -1)
        draft_logits = self.draft_model.apply_logits_head(
            base_logits,
            prev_token_ids=prev_token_ids,
            hidden_states=hidden,
        )
        vocab_size = draft_logits.shape[-1]
        cross_entropy = F.cross_entropy(
            draft_logits.reshape(-1, vocab_size),
            target_ids.reshape(-1),
            reduction="none",
        ).reshape_as(target_ids)
        ce_num = (cross_entropy * loss_weights).sum()

        zero = ce_num.new_zeros(())
        l1_num = zero
        confidence_num = zero
        confidence_error_num = zero
        teacher_agreement_num = zero
        teacher_top1_num = zero
        draft_top1_num = zero
        tau_num = zero
        tau_den = zero
        accept_probability = None

        draft_probabilities = None
        teacher_ids = None
        if aligned_target_hidden is not None:
            with torch.no_grad():
                target_logits = self.lm_head(
                    aligned_target_hidden.reshape(
                        batch_size,
                        num_blocks * block_size,
                        -1,
                    )
                ).reshape_as(draft_logits)
                target_probabilities = torch.softmax(target_logits.float(), dim=-1)
                teacher_ids = target_logits.argmax(dim=-1)
            draft_probabilities = torch.softmax(draft_logits.float(), dim=-1)
            l1_per_token = (
                (draft_probabilities - target_probabilities).abs().sum(dim=-1)
            )
            accept_probability = (1.0 - 0.5 * l1_per_token).clamp(0.0, 1.0)
            if self.dspark_l1_loss_alpha > 0:
                l1_num = (l1_per_token * loss_weights).sum()

        confidence_pred = self.draft_model.predict_confidence(
            hidden,
            prev_token_ids=prev_token_ids,
        )
        if confidence_pred is not None and self.dspark_confidence_head_alpha > 0:
            if accept_probability is None:
                raise ValueError(
                    "DSpark confidence loss requires target_last_hidden_states"
                )
            confidence_per_token = F.binary_cross_entropy_with_logits(
                confidence_pred.float(),
                accept_probability.detach(),
                reduction="none",
            )
            confidence_num = (confidence_per_token * loss_weights).sum()
            confidence_error_num = (
                (confidence_pred.float().sigmoid() - accept_probability).abs()
                * loss_weights
            ).sum()

        with torch.no_grad():
            predicted_ids = draft_logits.argmax(dim=-1)
            correct = ((predicted_ids == target_ids) & eval_mask).float()
            correct_num = correct.sum()
            eval_den = eval_mask.float().sum()
            ce_position_num = (cross_entropy.detach() * eval_mask).sum(dim=(0, 1))
            correct_position_num = correct.sum(dim=(0, 1))
            position_den = eval_mask.float().sum(dim=(0, 1))
            if aligned_target_hidden is not None:
                assert draft_probabilities is not None and teacher_ids is not None
                teacher_agreement_num = (
                    (predicted_ids == teacher_ids).float() * eval_mask
                ).sum()
                teacher_top1_num = (
                    target_probabilities.max(dim=-1).values * eval_mask
                ).sum()
                draft_top1_num = (
                    draft_probabilities.max(dim=-1).values * eval_mask
                ).sum()
                valid_blocks = eval_mask.any(dim=-1).float()
                accepted_expectation = (
                    accept_probability.detach() * eval_mask
                ).cumprod(dim=-1).sum(dim=-1) + 1.0
                tau_num = (accepted_expectation * valid_blocks).sum()
                tau_den = valid_blocks.sum()

        return (
            ce_num,
            l1_num,
            confidence_num,
            confidence_error_num,
            correct_num,
            eval_den,
            ce_position_num,
            correct_position_num,
            position_den,
            teacher_agreement_num,
            teacher_top1_num,
            draft_top1_num,
            tau_num,
            tau_den,
        )

    def _compute_dspark_loss(
        self,
        *,
        output_hidden: torch.Tensor,
        target_ids: torch.Tensor,
        eval_mask: torch.Tensor,
        prev_token_ids: torch.Tensor,
        safe_label_indices: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Token-pooled DSpark objective with bounded vocab-logit memory."""

        batch_size, num_blocks, block_size = target_ids.shape
        hidden_4d = output_hidden.reshape(
            batch_size,
            num_blocks,
            block_size,
            -1,
        )
        loss_weights = self._dspark_loss_weight_mask(eval_mask)
        local_loss_den = loss_weights.sum()
        need_target = self.dspark_l1_loss_alpha > 0 or (
            self.dspark_confidence_head_alpha > 0
            and getattr(self.draft_model, "confidence_head", None) is not None
        )
        aligned_target_hidden = None
        if need_target:
            if target_last_hidden_states is None:
                raise ValueError(
                    "DSpark L1/confidence loss requires target_last_hidden_states"
                )
            aligned_target_hidden = self._aligned_target_hidden(
                target_last_hidden_states,
                safe_label_indices,
            )

        totals = checkpointed_chunk_reduce(
            self._dspark_objective_chunk_terms,
            hidden_4d,
            prev_token_ids,
            target_ids,
            loss_weights,
            eval_mask,
            aligned_target_hidden,
            chunk_size=self.objective_chunk_blocks,
            dim=1,
        )

        (
            ce_num,
            l1_num,
            confidence_num,
            confidence_error_num,
            correct_num,
            eval_den,
            ce_position_num,
            correct_position_num,
            position_den,
            teacher_agreement_num,
            teacher_top1_num,
            draft_top1_num,
            tau_num,
            tau_den,
        ) = totals

        global_loss_den = local_loss_den.detach().clone()
        world_size = 1
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            if world_size > 1:
                dist.all_reduce(global_loss_den, op=dist.ReduceOp.SUM)
        if float(global_loss_den) <= 0:
            raise ValueError("DSpark objective has no supervised target tokens")
        loss = (
            world_size
            * (
                self.dspark_ce_loss_alpha * ce_num
                + self.dspark_l1_loss_alpha * l1_num
                + self.dspark_confidence_head_alpha * confidence_num
            )
            / global_loss_den
        )

        ratio_metrics = {
            "acc": (correct_num, eval_den),
            "ce_loss": (ce_num.detach(), local_loss_den.detach()),
            "l1_loss": (l1_num.detach(), local_loss_den.detach()),
            "confidence_loss": (
                confidence_num.detach(),
                local_loss_den.detach(),
            ),
            "confidence_abs_error": (
                confidence_error_num.detach(),
                local_loss_den.detach(),
            ),
            "ce_position": (ce_position_num, position_den),
            "accuracy_position": (correct_position_num, position_den),
        }
        if aligned_target_hidden is not None:
            ratio_metrics.update(
                {
                    "teacher_agreement": (teacher_agreement_num, eval_den),
                    "teacher_top1_prob": (teacher_top1_num, eval_den),
                    "draft_top1_prob": (draft_top1_num, eval_den),
                    "tau_probabilistic": (tau_num, tau_den),
                }
            )
        metrics: Dict[str, object] = {
            "ratio_metrics": {
                name: (numerator.detach(), denominator.detach())
                for name, (numerator, denominator) in ratio_metrics.items()
            },
            "accuracy_denom": eval_den.detach(),
        }
        accuracy = correct_num / eval_den.clamp_min(1.0)
        return loss, {"accuracy": accuracy.detach(), **metrics}

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
        max_valid_anchors: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Parallel DSpark training forward pass."""
        if self.attention_backend == "flex_attention" and not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
        anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            max_valid_anchors=max_valid_anchors,
        )

        (
            target_ids,
            eval_mask,
            safe_label_indices,
        ) = self._build_dspark_labels_and_mask(
            input_ids=input_ids,
            loss_mask=loss_mask,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
        )
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
        prev_token_ids = torch.cat(
            [anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]],
            dim=-1,
        )
        loss, metrics = self._compute_dspark_loss(
            output_hidden=output_hidden,
            target_ids=target_ids,
            eval_mask=eval_mask,
            prev_token_ids=prev_token_ids,
            safe_label_indices=safe_label_indices,
            target_last_hidden_states=target_last_hidden_states,
        )
        accuracy = metrics.pop("accuracy")
        return loss, accuracy, metrics
