#!/usr/bin/env python3
"""A target answered by SGLang's spec-capture server instead of a local copy.

The evaluator asks its target one thing: for a chunk of tokens after the
committed prefix, the hidden state before lm_head, and the taps the draft
reads. The capture server the online runs already use does both for a
prefill-only request: it writes ``last_hidden`` (after the final norm, the
training target) and ``aux`` (the requested layers' hidden states) for every
position the request computed into a Mooncake store, and returns their keys.
The committed prefix stays in the server's cache, so a step computes only its
new tokens, and rejected ones are never sent again, which retires the rollback
and the replay forward with it.

Nothing of the target runs here but its embedding, its lm_head and, for a tkv
draft, the frozen K/V projections of the paired layers.
"""

from __future__ import annotations

import os
from math import prod
from typing import Callable, Optional
from uuid import uuid4

import torch

from specforge.modeling.target.checkpoint import (
    list_checkpoint_keys,
    resolve_checkpoint_dir,
)
from specforge.modeling.target.target_utils import (
    TargetEmbeddingsAndHead,
    target_text_config,
)
from specforge.runtime.contracts import FeatureSpec, SampleRef

EMBED = "embed_tokens.weight"


def _post(url: str, body: dict, timeout: float):
    import requests

    response = requests.post(url, json=body, timeout=timeout)
    if not response.ok:
        raise RuntimeError(
            f"the capture server answered HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )
    return response.json()


def _bytes(spec: FeatureSpec) -> int:
    return (
        prod(spec.shape)
        * torch.empty((), dtype=getattr(torch, spec.dtype)).element_size()
    )


def load_heads(target_path: str, *, dtype, device, trust_remote_code: bool = False):
    """The target's embedding and lm_head the way training loads them, and the embedding's key."""
    directory = resolve_checkpoint_dir(target_path)
    embedding = [key for key in list_checkpoint_keys(directory) if key.endswith(EMBED)]
    language = [key for key in embedding if ".language_model." in key]
    if len(language) == 1:
        embed_key = language[0]
    elif len(embedding) == 1:
        embed_key = embedding[0]
    else:
        raise ValueError(
            f"cannot tell the embedding tensor in {directory}: {embedding}"
        )
    heads = TargetEmbeddingsAndHead.from_pretrained(
        directory,
        embed_key=embed_key,
        device=device,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    return heads, embed_key


class CaptureClient:
    """One prefill-only request per call; what comes back is the server's to cache.

    The training transport forces a full prefill on every request (a fresh
    cache namespace each time) and rejects a capture shorter than the prompt.
    The evaluator wants the prefix to stay cached: each problem gets one
    namespace (``extra_key``), so its first request is a full prefill whose
    rows cover the prompt, and every later one computes only its new tokens
    and returns their rows, a suffix of what was sent.
    """

    features = {"aux": "aux_hidden_states", "last_hidden": "last_hidden"}

    def __init__(
        self,
        server_url: str,
        store,
        *,
        strategy: str,
        run_id: str = "acceptance",
        timeout: float = 300.0,
        post: Optional[Callable] = None,
    ):
        self.base_url = server_url.rstrip("/")
        self.store = store
        self.strategy = strategy
        self.run_id = run_id
        # the shards of one run share the store's namespace: ids carry the process
        self.prefix = f"{run_id}-{os.getpid()}"
        self.timeout = timeout
        self.post = post or _post
        self.requests = 0
        self.rows: list = []
        self.aux_layer_ids: list = []

    def capture(self, input_ids: list, key: Optional[str] = None) -> dict:
        """The taps ``[1, n, layers * H]`` and the last hidden ``[1, n, H]`` of one request."""
        self.requests += 1
        sample_id = f"{self.prefix}-{self.requests}"
        self.store.track_external_attempt(
            sample_id, generation=1, feature_names=list(self.features.values())
        )
        body = {
            "input_ids": [list(input_ids)],
            "extra_key": key,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 0},
            "spec_capture": [
                {
                    "store_id": self.store.store_id,
                    "sample_id": sample_id,
                    "gen": 1,
                    "replace": False,
                    "features": self.features,
                    "passthrough": [],
                }
            ],
        }
        answer = self.post(f"{self.base_url}/generate", body, self.timeout)
        while isinstance(answer, list):
            if len(answer) != 1:
                raise RuntimeError(
                    f"the capture server answered {len(answer)} rows for one request"
                )
            answer = answer[0]
        result = (answer.get("meta_info") or {}).get("spec_capture")
        if not result:
            raise RuntimeError(
                "the capture server answered without a spec_capture result: is it "
                "launched with --enable-spec-capture?"
            )
        if result.get("error"):
            raise RuntimeError(
                f"the capture server failed the request: {result['error']}"
            )
        seen = (
            str(result.get("sample_id")),
            int(result.get("gen", -1)),
            str(result.get("store_id")),
        )
        if seen != (sample_id, 1, str(self.store.store_id)):
            raise RuntimeError(f"the capture server answered another request: {seen}")
        self.aux_layer_ids = list(result.get("aux_layer_ids") or [])
        tensors = self.from_store(result, list(self.features.values()))
        missing = [name for name in self.features.values() if name not in tensors]
        if missing:
            raise RuntimeError(f"the capture left out {missing}")
        self.rows.append(int(tensors[self.features["aux"]].shape[1]))
        return {kind: tensors[name] for kind, name in self.features.items()}

    def from_store(self, result: dict, names: list) -> dict:
        """Read the server-written tensors through the run's own Mooncake store."""
        sample_id = str(result["sample_id"])
        specs = {
            name: FeatureSpec(
                name=name,
                shape=tuple(int(dim) for dim in meta["shape"]),
                dtype=str(meta["dtype"]),
            )
            for name, meta in result["features"].items()
        }
        ref = SampleRef(
            sample_id=sample_id,
            run_id=self.run_id,
            source_task_id=sample_id,
            feature_store_uri=f"mooncake://{result['store_id']}/{sample_id}",
            feature_keys={name: f"{sample_id}/{name}" for name in specs},
            feature_specs=specs,
            strategy=self.strategy,
            num_tokens=max((spec.shape[1] for spec in specs.values()), default=0),
            estimated_bytes=sum(_bytes(spec) for spec in specs.values()),
            metadata={
                "run_id": self.run_id,
                "source_task_id": sample_id,
                "strategy": self.strategy,
                "transport": "sglang_server_capture",
                "server": self.base_url,
                "generation": int(result["gen"]),
            },
        )
        self.store.adopt(ref)
        tensors, handle = self.store.get(ref, device="cpu", names=names)
        self.store.release(handle, reason="evaluated")
        return tensors


class Capture:
    """What the server returned for one chunk: the hidden before lm_head and the taps."""

    def __init__(self, hidden, taps):
        self.last_hidden_state = hidden  # [1, L, H]
        self.taps = taps  # [L, layers, H]

    def rows(self, keep: int):
        return Capture(self.last_hidden_state[:, :keep], self.taps[:keep])


class ServerTarget:
    """The target as the capture server answers it: no body runs here.

    The calls are the in-process target's. ``run`` sends the committed prefix
    and the chunk; the rows come back for a suffix of what was sent, so the
    chunk's are the last ones. ``truncate`` keeps the accepted prefix of a
    chunk instead of rolling the cache back and replaying it.
    """

    def __init__(self, heads, client: CaptureClient, aux_layer_ids, embed_key: str):
        self.model = heads  # all of the target that runs here
        self.head, self.embed_tokens = heads.lm_head, heads.embed_tokens
        self.config = target_text_config(heads.config)
        self.home = self.head.weight.device
        self.stack = None
        self.embed_key = embed_key
        self.client, self.aux_layer_ids = client, list(aux_layer_ids)
        self.where = {layer: index for index, layer in enumerate(self.aux_layer_ids)}
        self.ids: list = []
        self.last: Optional[Capture] = None
        self.key: Optional[str] = None

    def reset(self) -> None:
        """Start a problem: a cache namespace of its own, so nothing of another one is reused."""
        self.ids = []
        self.key = uuid4().hex

    def run(self, tokens, start: int, output_hidden_states: bool = True):
        ids = self.ids[:start] + list(tokens)
        captured = self.client.capture(ids, self.key)
        order = self.client.aux_layer_ids
        if sorted(order) != sorted(self.aux_layer_ids):
            raise ValueError(
                f"the server captures layers {order}, the draft reads "
                f"{self.aux_layer_ids}: start it with --spec-capture-aux-layer-ids "
                f"{self.aux_layer_ids}"
            )
        if captured["aux"].shape[1] < len(tokens):
            raise RuntimeError(
                f"the capture server returned {captured['aux'].shape[1]} rows for a "
                f"chunk of {len(tokens)} tokens"
            )
        hidden = captured["last_hidden"][:, -len(tokens) :].to(self.home)
        taps = captured["aux"][0, -len(tokens) :].reshape(len(tokens), len(order), -1)
        taps = taps[:, [order.index(layer) for layer in self.aux_layer_ids]]
        self.ids = ids
        self.last = Capture(hidden, taps.to(self.home))
        return self.last

    def logits(self, out, last_only: bool = False) -> torch.Tensor:
        """Next-token logits of every chunk position, or just the last, in fp32."""
        hidden = out.last_hidden_state[:, -1:] if last_only else out.last_hidden_state
        return self.head(hidden)[0].float()

    def states(self, out, layers, rows) -> torch.Tensor:
        """The taps of capture ids ``layers`` at ``rows``: ``[1, n, L, H]``."""
        return torch.stack(
            [out.taps[rows, self.where[layer]] for layer in layers], dim=1
        )[None]

    def snapshot(self):
        return None

    def rollback(self, start: int, snapshot) -> None:
        self.ids = self.ids[:start]

    def truncate(
        self,
        chunk: list[int],
        start: int,
        keep: int,
        snapshot,
        output_hidden_states: bool = True,
    ):
        """Keep the accepted head of the last chunk; the server already computed it."""
        self.ids = self.ids[:start] + list(chunk[:keep])
        return self.last.rows(keep)
