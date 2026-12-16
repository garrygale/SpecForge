# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The typed run config behind the single ``specforge train`` entry point.

The schema intentionally describes a *run*, not a legacy Python script.  Model
assembly, prompt preparation, topology and the strategy-specific objective live
behind this one validated contract.  YAML or JSON on disk and dotted CLI
overrides both re-validate through the same schema.
"""

from __future__ import annotations

import copy
import json
import os
from typing import List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

# SGLang reserves one generated-token slot plus five internal slots, and its
# request validator rejects ``input_len >= context_len - 6``.  Accepting a
# prompt whose length is exactly ``data.max_length`` therefore needs 7 slots.
SGLANG_CAPTURE_CONTEXT_HEADROOM = 7


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictConfigModel):
    target_model_path: str
    #: Draft config as a local JSON file, a directory containing config.json,
    #: or a Hugging Face repository. EAGLE3, P-EAGLE, and DFlash can derive it
    #: from the target when omitted.
    draft_model_config: Optional[str] = None
    #: Load draft weights only. Unlike training.resume_from, this never restores
    #: optimizer/scheduler state, counters, data position, or RNG state.
    draft_checkpoint_path: Optional[str] = None
    #: Optional architecture override. Auto-generated defaults preserve the
    #: former trainers: EAGLE3=1, P-EAGLE=4, DFlash=1.
    draft_num_hidden_layers: Optional[int] = Field(default=None, gt=0)
    #: Optional DFlash block-size override (auto-generated default: 16).
    draft_block_size: Optional[int] = Field(default=None, gt=0)
    #: Online capture always runs on an external SGLang server; the in-process
    #: HF/custom target backends were removed with the server-only cutover, so
    #: configs naming them fail at load instead of being silently ignored.
    target_backend: Literal["sglang"] = "sglang"
    #: Retained for offline/config migration only. The server-only online path
    #: transports complete feature records and does not shard target outputs in
    #: the trainer.
    shard_target_output: bool = False
    #: Input family consumed by the capture provider. Built-in algorithms support
    #: text only; unsupported modalities fail during application resolution.
    input_modality: str = "text"
    trust_remote_code: bool = False
    #: Enable Liger Qwen3 RMSNorm/SwiGLU kernels for DFlash. Requires ``specforge[liger]``.
    use_liger_kernel: bool = False
    embedding_key: str = "model.embed_tokens.weight"
    lm_head_key: str = "lm_head.weight"
    #: t2d/d2t vocab-mapping tensor file for the draft ("" = model has none).
    vocab_mapping_path: str = ""
    #: copy the frozen target embedding into the draft before training.
    load_target_embedding: bool = True
    #: aux hidden-state layer ids to capture (None = backend defaults).
    aux_hidden_state_layer_ids: Optional[List[int]] = None
    torch_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    cache_dir: Optional[str] = None
    #: DFlash-family and P-EAGLE mask token. ``None`` resolves it from the
    #: draft config, then the target tokenizer.
    mask_token_id: Optional[int] = None
    #: Explicit tokenizer padding ID for released targets whose tokenizer
    #: metadata omits it or whose padding row is outside the unpadded vocab.
    tokenizer_pad_token_id: Optional[int] = Field(default=None, ge=0)
    #: SGLang target-engine tuning. Ignored by hf/custom backends.
    sglang_attention_backend: str = "flashinfer"
    sglang_mem_fraction_static: float = Field(default=0.4, gt=0.0, le=1.0)
    #: Keep the historical managed-local behavior by default. Hybrid targets
    #: such as Inkling require the radix tree and can opt back in explicitly.
    #: Disabling it is also required for hybrid linear-attention/Mamba targets
    #: on ROCm, whose mamba radix-cache ``extra_buffer`` strategy asserts
    #: CUDA/MUSA/NPU (FLA) at server init.
    sglang_disable_radix_cache: bool = True
    sglang_context_length: Optional[int] = Field(default=None, gt=0)
    sglang_enable_nccl_nvls: bool = False
    sglang_enable_symm_mem: bool = False
    sglang_enable_torch_compile: bool = False
    sglang_enable_dp_attention: bool = False
    sglang_enable_dp_lm_head: bool = False
    sglang_ep_size: int = Field(default=1, gt=0)
    sglang_max_running_requests: Optional[int] = Field(default=None, gt=0)
    sglang_max_total_tokens: Optional[int] = Field(default=None, gt=0)
    sglang_dp_size: Optional[int] = Field(default=None, gt=0)
    sglang_moe_a2a_backend: Optional[str] = None
    sglang_moe_runner_backend: Optional[str] = None
    sglang_page_size: Optional[int] = Field(default=None, gt=0)
    sglang_quantization: Optional[str] = None
    sglang_fp4_gemm_runner_backend: Optional[str] = None
    sglang_mamba_radix_cache_strategy: Optional[str] = None
    sglang_max_mamba_cache_size: Optional[int] = Field(default=None, gt=0)
    sglang_swa_full_tokens_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
    )
    sglang_mamba_full_memory_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def _validate_input_modality(self):
        if (
            not self.input_modality
            or self.input_modality.strip() != self.input_modality
            or any(character.isspace() for character in self.input_modality)
        ):
            raise ValueError(
                "model.input_modality must be a non-empty plugin identifier "
                "without whitespace"
            )
        return self


class DataConfig(StrictConfigModel):
    #: online mode — raw conversation JSON/JSONL.
    train_data_path: str = ""
    #: online mode — already-tokenized JSONL records.
    prompts_path: str = ""
    #: offline mode — directory of precomputed hidden-state .ckpt files.
    hidden_states_path: str = ""
    #: Reserved migration field. Online evaluation is unsupported; keep empty.
    eval_data_path: str = ""
    #: offline evaluation — directory of precomputed hidden-state .ckpt files.
    eval_hidden_states_path: str = ""
    max_length: int = Field(default=2048, gt=0)
    chat_template: str = "llama3"
    is_preformatted: bool = False
    train_only_last_turn: bool = False
    #: Root directory for the image paths carried by multimodal training
    #: data (model.input_modality="image"). Image bytes are read from disk
    #: lazily and never enter the tokenization cache.
    image_root: str = ""
    #: Multimodal processor pixel bounds. MUST equal the capture server's
    #: --mm-min-pixels/--mm-max-pixels: they decide the image token grid, so
    #: any local/server disagreement shifts the expansion and the captured
    #: sequence no longer matches the prepared input_ids.
    image_min_pixels: Optional[int] = Field(default=None, gt=0)
    image_max_pixels: Optional[int] = Field(default=None, gt=0)
    build_dataset_num_proc: int = Field(default=8, gt=0)
    #: Ordered background feature-loader workers. ``None`` preserves the
    #: former strategy defaults (EAGLE/P-EAGLE=4, DFlash-family=8).
    dataloader_num_workers: Optional[int] = Field(default=None, ge=0)
    cache_dir: str = "./cache"
    cache_key: Optional[str] = None
    max_prompts: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _exactly_one_source(self):
        sources = [
            bool(self.train_data_path),
            bool(self.prompts_path),
            bool(self.hidden_states_path),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "set exactly one of data.train_data_path (raw online data), "
                "data.prompts_path (pre-tokenized online data), or "
                "data.hidden_states_path (offline features)"
            )
        return self


class TrackingConfig(StrictConfigModel):
    """Optional experiment tracking behind the trainer's logger seam."""

    report_to: Literal["none", "wandb", "tensorboard", "swanlab", "mlflow"] = "none"
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_key: Optional[str] = None
    wandb_offline: bool = False
    wandb_dir: Optional[str] = None
    swanlab_project: Optional[str] = None
    swanlab_name: Optional[str] = None
    swanlab_key: Optional[str] = None
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: Optional[str] = None
    mlflow_run_name: Optional[str] = None


class ProfilingConfig(StrictConfigModel):
    """Per-rank PyTorch trace window in completed optimizer steps."""

    enabled: bool = False
    start_step: int = Field(default=30, ge=0)
    num_steps: int = Field(default=4, gt=0)
    record_shapes: bool = False


class RuntimeConfig(StrictConfigModel):
    """Streaming bounds shared by unified disaggregated producer roles."""

    producer_lease: int = Field(default=8, gt=0)
    producer_concurrency: int = Field(default=1, gt=0)
    in_flight_high_watermark: int = Field(default=256, gt=0)
    in_flight_low_watermark: int = Field(default=192, ge=0)
    resident_high_watermark_bytes: Optional[int] = Field(default=None, gt=0)
    resident_low_watermark_bytes: Optional[int] = Field(default=None, ge=0)
    feature_store_max_resident_bytes: Optional[int] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_watermarks(self):
        if self.in_flight_low_watermark > self.in_flight_high_watermark:
            raise ValueError(
                "runtime.in_flight_low_watermark must be <= "
                "runtime.in_flight_high_watermark"
            )
        if (
            self.resident_high_watermark_bytes is None
            and self.resident_low_watermark_bytes is not None
        ):
            raise ValueError(
                "runtime.resident_low_watermark_bytes requires "
                "runtime.resident_high_watermark_bytes"
            )
        if (
            self.resident_high_watermark_bytes is not None
            and self.resident_low_watermark_bytes is not None
            and self.resident_low_watermark_bytes > self.resident_high_watermark_bytes
        ):
            raise ValueError(
                "runtime.resident_low_watermark_bytes must be <= "
                "runtime.resident_high_watermark_bytes"
            )
        if (
            self.feature_store_max_resident_bytes is not None
            and self.resident_high_watermark_bytes is not None
            and self.feature_store_max_resident_bytes
            < self.resident_high_watermark_bytes
        ):
            raise ValueError(
                "runtime.feature_store_max_resident_bytes must be >= "
                "runtime.resident_high_watermark_bytes"
            )
        return self


class TrainerDeploymentConfig(StrictConfigModel):
    """Process topology used by the unified CLI launcher."""

    nnodes: int = Field(default=1, gt=0)
    nproc_per_node: int = Field(default=1, gt=0)
    #: Node-local identity. Shared multi-node configs normally provide this
    #: through ``specforge train --node-rank`` instead.
    node_rank: Optional[int] = Field(default=None, ge=0)
    master_addr: Optional[str] = None
    master_port: int = Field(default=29500, gt=0, le=65535)

    @model_validator(mode="after")
    def _validate_topology(self):
        if self.node_rank is not None and self.node_rank >= self.nnodes:
            raise ValueError(
                "deployment.trainer.node_rank must be smaller than "
                "deployment.trainer.nnodes"
            )
        if self.nnodes > 1 and not self.master_addr:
            raise ValueError(
                "deployment.trainer.master_addr is required when nnodes > 1"
            )
        return self


def _validate_cuda_devices(devices: List[str], *, field_name: str) -> None:
    for device in devices:
        if not device or device.strip() != device or "," in device:
            raise ValueError(
                f"{field_name} entries must be non-empty CUDA device tokens "
                f"without whitespace or commas, got {device!r}"
            )
    if len(set(devices)) != len(devices):
        raise ValueError(f"{field_name} must not contain duplicate CUDA devices")


class ManagedLocalMooncakeConfig(StrictConfigModel):
    """One loopback Mooncake master owned by the local CLI supervisor."""

    rpc_port: int = Field(default=35551, gt=0, le=65535)
    metadata_port: int = Field(default=35880, gt=0, le=65535)
    metrics_port: int = Field(default=35903, gt=0, le=65535)
    local_hostname: str = "127.0.0.1"
    protocol: Literal["tcp", "rdma"] = "tcp"
    rdma_devices: Optional[str] = None
    global_segment_size_bytes: int = Field(default=32 << 30, gt=0)
    local_buffer_size_bytes: int = Field(default=1 << 30, gt=0)
    startup_timeout_s: float = Field(default=60.0, gt=0)
    #: Master key-lease TTL (ms) forwarded to ``mooncake_master
    #: --default_kv_lease_ttl``. The consumer's teardown drain allows about
    #: 19.5s for leases to settle. Keep the managed-local default at 500ms so
    #: normal shutdown does not spend several seconds waiting for an expired
    #: read lease; set null to inherit Mooncake's server default.
    default_kv_lease_ttl_ms: Optional[int] = Field(default=500, gt=0)

    @model_validator(mode="after")
    def _validate_endpoint(self):
        ports = (self.rpc_port, self.metadata_port, self.metrics_port)
        if len(set(ports)) != len(ports):
            raise ValueError("managed_local Mooncake ports must be unique")
        if (
            not self.local_hostname
            or self.local_hostname.strip() != self.local_hostname
        ):
            raise ValueError(
                "managed_local.mooncake.local_hostname must be non-empty and "
                "must not contain surrounding whitespace"
            )
        return self


class ManagedLocalCaptureServerConfig(StrictConfigModel):
    """One patched SGLang capture server owned by the local supervisor.

    ``cuda_visible_devices`` holds plain device ordinals; the launcher maps
    them to the accelerator's visibility env var.
    """

    port: int = Field(gt=0, le=65535)
    cuda_visible_devices: List[str] = Field(min_length=1)
    tp_size: int = Field(default=1, gt=0)
    #: Optional server-specific override. When omitted, inherit the canonical
    #: model.sglang_mem_fraction_static setting instead of silently shadowing it.
    mem_fraction_static: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    attention_backend: Optional[str] = None
    startup_timeout_s: float = Field(default=1800.0, gt=0)

    @model_validator(mode="after")
    def _validate_devices(self):
        _validate_cuda_devices(
            self.cuda_visible_devices,
            field_name="managed_local.capture_servers[].cuda_visible_devices",
        )
        if len(self.cuda_visible_devices) != self.tp_size:
            raise ValueError(
                "managed_local capture server tp_size must equal the number of "
                "cuda_visible_devices"
            )
        return self


class ManagedLocalStackConfig(StrictConfigModel):
    """Opt-in ownership of a complete single-node online capture stack.

    ``trainer_cuda_visible_devices`` holds plain device ordinals; the
    launcher maps them to the accelerator's visibility env var.
    """

    trainer_cuda_visible_devices: List[str] = Field(min_length=1)
    mooncake: ManagedLocalMooncakeConfig = Field(
        default_factory=ManagedLocalMooncakeConfig
    )
    capture_servers: List[ManagedLocalCaptureServerConfig] = Field(min_length=1)
    shutdown_grace_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _validate_local_resources(self):
        _validate_cuda_devices(
            self.trainer_cuda_visible_devices,
            field_name="managed_local.trainer_cuda_visible_devices",
        )
        mooncake_ports = {
            self.mooncake.rpc_port,
            self.mooncake.metadata_port,
            self.mooncake.metrics_port,
        }
        capture_ports = [server.port for server in self.capture_servers]
        if len(set(capture_ports)) != len(capture_ports):
            raise ValueError("managed_local capture server ports must be unique")
        overlap = mooncake_ports.intersection(capture_ports)
        if overlap:
            raise ValueError(
                "managed_local capture and Mooncake ports must not overlap: "
                f"{sorted(overlap)}"
            )

        server_devices = [
            device
            for server in self.capture_servers
            for device in server.cuda_visible_devices
        ]
        if len(set(server_devices)) != len(server_devices):
            raise ValueError(
                "managed_local capture servers must not share CUDA devices"
            )
        overlap_devices = set(server_devices).intersection(
            self.trainer_cuda_visible_devices
        )
        if overlap_devices:
            raise ValueError(
                "managed_local capture and trainer CUDA devices must be disjoint: "
                f"{sorted(overlap_devices)}"
            )
        return self


class DisaggregatedDeploymentConfig(StrictConfigModel):
    """Shared, non-secret topology for producer/consumer launch planning."""

    #: Attempt-scoped shared directory.  The launcher derives refs, manifest,
    #: and lifecycle markers beneath it.
    control_dir: str
    #: Per-request HTTP timeout for the producer's batched capture POSTs.
    #: The server holds the response until the Mooncake sink has durably
    #: written the whole batch's tensors, which for multimodal captures can
    #: hold the connection for the full transfer -- raise this (and keep
    #: proxies out of the path) instead of letting the connection drop and
    #: the lease retry from scratch. None keeps the adapter default (300 s).
    capture_timeout_s: Optional[float] = Field(default=None, gt=0)
    #: Optional node-local root for the online consumer SQLite/WAL. When
    #: omitted, the historical control_dir-derived path remains in use.
    consumer_state_dir: Optional[str] = None
    #: Optional rank-0 HTTP relay for per-rank online inboxes.  This removes the
    #: shared-filesystem requirement between trainer nodes while keeping the
    #: authority-owned source channel and SQLite/WAL on trainer node 0.
    inbox_server_url: Optional[str] = None
    backend: Literal["shared_dir", "mooncake"]
    store_root: Optional[str] = None
    store_id: Optional[str] = None
    server_urls: List[str] = Field(default_factory=list)
    #: Capture request format for external SGLang servers.
    server_capture: Literal["patch", "plugin"] = "patch"
    mooncake_metadata_server: Optional[str] = None
    mooncake_master_server_addr: Optional[str] = None
    mooncake_local_hostname: Optional[str] = None
    mooncake_protocol: Optional[str] = None
    mooncake_rdma_devices: Optional[str] = None
    #: Offline Mooncake producers own ingested feature objects until the
    #: consumer acknowledges them, so they require a positive segment. Online
    #: capture remains server-owned and the launcher forces client segments to
    #: zero for both SpecForge roles.
    producer_segment_size: Optional[int] = Field(default=None, gt=0)
    client_buffer_size: int = Field(default=256 << 20, gt=0)
    idle_timeout_s: Optional[float] = Field(default=None, gt=0)
    peer_wait_timeout_s: Optional[float] = Field(default=None, gt=0)
    producer_hold_s: Optional[float] = Field(default=None, gt=0)
    #: SIGTERM-to-SIGKILL grace for a plain (non-managed) supervisor teardown.
    #: Workers translate SIGTERM into cleanup (Mooncake drains, checkpoint
    #: flush, failure sentinels), so this window must cover that work.
    #: managed_local supervisors use managed_local.shutdown_grace_s instead.
    shutdown_grace_s: float = Field(default=30.0, gt=0)
    managed_local: Optional[ManagedLocalStackConfig] = None

    @model_validator(mode="after")
    def _validate_store(self):
        if not self.control_dir:
            raise ValueError("deployment.disaggregated.control_dir must not be empty")
        if self.consumer_state_dir is not None and (
            not self.consumer_state_dir
            or self.consumer_state_dir.strip() != self.consumer_state_dir
        ):
            raise ValueError(
                "deployment.disaggregated.consumer_state_dir must be non-empty "
                "and must not contain surrounding whitespace"
            )
        if self.inbox_server_url is not None:
            parsed = urlparse(self.inbox_server_url)
            if (
                parsed.scheme != "http"
                or not parsed.hostname
                or parsed.port is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in ("", "/")
                or parsed.params
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url must be an "
                    "http://host:port origin without credentials, path, query, "
                    "or fragment"
                )
        if self.backend == "shared_dir" and not self.store_root:
            raise ValueError(
                "deployment.disaggregated.store_root is required for shared_dir"
            )
        if self.managed_local is not None:
            if self.server_capture == "plugin":
                raise ValueError(
                    "deployment.disaggregated.server_capture=plugin requires "
                    "external SGLang capture servers"
                )
            if self.backend != "mooncake":
                raise ValueError("managed_local requires backend=mooncake")
            if self.store_root:
                raise ValueError("managed_local does not use store_root")
            if self.server_urls:
                raise ValueError(
                    "managed_local derives capture server URLs; do not set "
                    "deployment.disaggregated.server_urls"
                )
            configured_endpoints = {
                "mooncake_metadata_server": self.mooncake_metadata_server,
                "mooncake_master_server_addr": self.mooncake_master_server_addr,
                "mooncake_local_hostname": self.mooncake_local_hostname,
                "mooncake_protocol": self.mooncake_protocol,
                "mooncake_rdma_devices": self.mooncake_rdma_devices,
            }
            explicit = [name for name, value in configured_endpoints.items() if value]
            if explicit:
                raise ValueError(
                    f"managed_local derives Mooncake endpoints; do not set {explicit}"
                )
            if self.producer_segment_size is not None:
                raise ValueError(
                    "managed_local online capture is server-owned; do not set "
                    "producer_segment_size"
                )
        return self


class DeploymentConfig(StrictConfigModel):
    """User-facing launch topology for ``specforge train``."""

    mode: Literal["local_colocated", "disaggregated"] = "local_colocated"
    trainer: TrainerDeploymentConfig = Field(default_factory=TrainerDeploymentConfig)
    disaggregated: Optional[DisaggregatedDeploymentConfig] = None

    @model_validator(mode="after")
    def _validate_mode(self):
        if self.mode == "disaggregated" and self.disaggregated is None:
            raise ValueError(
                "deployment.disaggregated is required when "
                "deployment.mode=disaggregated"
            )
        if self.mode != "disaggregated" and self.disaggregated is not None:
            raise ValueError(
                "deployment.disaggregated requires deployment.mode=disaggregated"
            )
        return self


class TrainingConfig(StrictConfigModel):
    strategy: str = "eagle3"
    num_epochs: int = Field(default=1, gt=0)
    max_steps: Optional[int] = Field(default=None, gt=0)
    total_steps: Optional[int] = Field(default=None, gt=0)
    batch_size: int = Field(default=1, gt=0)
    accumulation_steps: int = Field(default=1, gt=0)
    fsdp_sharding: Literal["SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"] = "SHARD_GRAD_OP"
    learning_rate: float = Field(default=1e-4, gt=0.0)
    lr_scheduler: Literal["cosine", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    #: Warmup ramp shape. ``cosine`` ramps as 0.5*(1-cos(pi*t/T)) so lr
    #: reaches peak with zero slope and joins the decay without the kink a
    #: linear ramp leaves at the warmup boundary.
    warmup_type: Literal["linear", "cosine"] = "linear"
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    #: Keep FP32 Adam masters and moments on CPU while the trainable draft
    #: remains on the accelerator.
    optimizer_cpu_offload: bool = False
    #: Optimizer over the fp32 master weights. ``muon`` routes full 2D
    #: hidden matrices through ``torch.optim.Muon`` (Newton-Schulz
    #: orthogonalized momentum) and keeps everything else — norms/biases,
    #: embeddings, vocab projections, table-like and 3D params — on AdamW.
    #: Requires torch>=2.9 and fsdp_sharding="NO_SHARD": the optimizer is
    #: built after the FSDP wrap, and any strategy that shards parameters
    #: leaves the draft's params as 1D flat-shard views, so no 2D matrix
    #: would ever reach Newton-Schulz.
    optimizer: Literal["adamw", "muon"] = "adamw"
    #: Muon group learning rate; ``None`` reuses ``learning_rate`` (the
    #: match_rms_adamw update scaling makes AdamW-tuned lr transfer).
    muon_lr: Optional[float] = Field(default=None, gt=0.0)
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    muon_nesterov: bool = True
    #: Decoupled weight decay inside the Muon group only. Moonlight pairs
    #: 0.1 with match_rms_adamw; 0.0 keeps an A/B against the wd-free
    #: AdamW baseline algorithm-pure.
    muon_weight_decay: float = Field(default=0.0, ge=0.0)
    muon_ns_steps: int = Field(default=5, ge=1)
    #: Update scaling: ``match_rms_adamw`` = 0.2*sqrt(max(m,n)) (Moonlight,
    #: AdamW lr transfer); ``original`` = sqrt(max(1, m/n)) (Keller Jordan).
    muon_adjust_lr: Literal["match_rms_adamw", "original"] = (
        "match_rms_adamw"
    )
    #: Extra name substrings forcing matching params onto the AdamW group.
    muon_adamw_name_hints: List[str] = Field(default_factory=list)
    #: Muon update-rule variant. ``vanilla`` = stock torch.optim.Muon.
    #: ``normuon`` rescales the orthogonalized update by a per-row RMS
    #: statistic EMA (arXiv 2510.05491); ``adamuon`` uses an element-wise
    #: second moment plus the paper's Sign transform (arXiv 2507.11005).
    #: Both keep the update RMS at 0.2 (match_rms_adamw target), so
    #: AdamW-tuned lr transfer is preserved and the variant only
    #: redistributes update mass.
    muon_variant: Literal["vanilla", "normuon", "adamuon"] = "vanilla"
    #: Second-moment decay for the non-vanilla variants (both papers use
    #: 0.95, matching the Muon momentum).
    muon_beta2: float = Field(default=0.95, ge=0.0, lt=1.0)
    #: AdamW second-moment decay. Applies to the fallback group under
    #: ``optimizer: muon`` and to the whole optimizer in pure AdamW runs.
    #: 0.999 is the historical default; (0.9, 0.95) is the LLM-era
    #: convention used by NorMuon and SpecOPD draft-training recipes.
    adamw_beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    ttt_length: int = Field(default=7, gt=0)
    attention_backend: Literal["eager", "sdpa", "flex_attention", "fa", "usp"] = (
        "flex_attention"
    )
    #: Trainer tensor parallelism. The unified runtime currently requires one;
    #: target-model TP belongs to external or managed capture servers.
    tp_size: int = Field(default=1, gt=0)
    sp_ulysses_size: int = Field(default=1, gt=0)
    sp_ring_size: int = Field(default=1, gt=0)
    dist_timeout: int = Field(default=10, gt=0)
    #: Acceptance-aware token objective. DFlash-family hard targets make
    #: ``alpha`` equivalent to CE; ``lambda`` mixes CE and TV.
    lk_loss_type: Optional[Literal["lambda", "alpha", "tv"]] = None
    kl_scale: float = 1.0
    kl_decay: float = 1.0
    #: Compute the teacher target_p, draft logits and loss only at supervised
    #: (loss-masked) positions instead of over the full sequence. Mathematically
    #: equivalent (the mean denominator is rescaled) and saves memory/compute on
    #: prompt-heavy data. Falls back to the full-length path for batch > 1 or when
    #: an lk_loss objective is used.
    trim_loss_positions: bool = False
    #: DFlash-family objective/model knobs.
    num_anchors: int = Field(default=512, gt=0)
    loss_decay_gamma: Optional[float] = None
    #: Anchor blocks per objective slice (0 = materialize all objective logits).
    objective_chunk_blocks: int = Field(default=128, ge=0)
    #: Verification-chain anchor mining (Draft-OPD-style): ``mined`` trains at
    #: the chain of speculative restart positions, re-mined each step from the
    #: current draft weights; ``random`` keeps the uniform sampler.
    anchor_policy: Literal["random", "mined"] = "random"
    #: Candidate anchors per no-grad mining chunk (memory/launch knob only).
    anchor_mining_chunk_candidates: int = Field(default=512, ge=1)
    #: Blocks per lm_head slice in the mining proposal pass; bounds the bf16
    #: [rows, vocab] argmax transients (256 blocks = 4096 rows ~ 2 GB at a
    #: 248k vocab). Semantically inert.
    anchor_mining_head_chunk_blocks: int = Field(default=256, ge=1)
    #: Mined-anchor loss variant: ``plain`` keeps the existing CE + slot-decay
    #: objective; ``opd`` replaces it with the Draft-OPD paper objective on
    #: the serving (corrected) path only — full-vocab forward KL over each
    #: cycle's committed prefix plus the gamma-weighted full-vocab reverse
    #: KL on the rejected suffix, combined per the paper's Eq. 13. The
    #: lambda_base base->final curriculum and the CE/TV path mixing are
    #: excluded from the opd objective (kept as telemetry). Domino only;
    #: requires ``anchor_policy: mined`` and the captured
    #: ``target_last_hidden_states``.
    mined_loss_variant: Literal["plain", "opd"] = "plain"
    #: Position decay of the rejected-suffix reverse-KL stream (Draft-OPD's gamma).
    mined_rejected_decay: float = Field(default=0.8, gt=0.0, le=1.0)
    #: lambda_rej of the paper's Eq. 13 (lambda_acc is fixed at 1).
    mined_rejected_weight: float = Field(default=1.0, ge=0.0)
    #: Cap the rejected stream to the first k rejected offsets per cycle
    #: (0 = full gamma-weighted suffix, the paper's setting). k=1 keeps only
    #: the first rejected token — paper v3 Table 5 shows it matches the full
    #: stream (tau 5.94 vs 5.95 avg on Qwen3-4B) and calls it the
    #: efficiency-oriented simplification; for us it is also the variant
    #: whose offline teacher exactly matches the paper's verify-conditioned
    #: teacher (they coincide on the accepted prefix).
    mined_rejected_max_offsets: int = Field(default=0, ge=0)
    #: Rows per vocab-materialization group in the opd KL streams; bounds the
    #: fp32 [rows, vocab] transients (~2 GB per tensor at a 248k vocab for
    #: 2048 rows, double-sided with autograd). Semantically inert.
    mined_opd_row_chunk: int = Field(default=2048, ge=1)
    loss_type: Literal[
        "dflash",
        "dpace",
        "dpace-cumulative-confidence-only",
        "dpace-continuation-value-only",
    ] = "dflash"
    dpace_alpha: float = 0.5
    #: Weight of the top-k path-selector objective for DFlash2 drafts.
    dflash2_selector_loss_alpha: float = Field(default=1.0, ge=0.0)
    #: Fraction of optimizer steps that train only the DFlash2 base objective.
    dflash2_selector_warmup_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Fraction of optimizer steps used to ramp the selector weight to its target.
    dflash2_selector_ramp_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Stop selector gradients at the unary/backbone boundary while preserving
    #: the primary DFlash/D-PACE/LK gradient path.
    dflash2_selector_stop_gradient: bool = False
    lambda_base_start: float = 1.0
    lambda_base_decay_ratio: float = 0.5
    #: Shape of the lambda_base fade-out over the decay window. ``linear``
    #: decays at a constant rate; ``cosine`` is 0.5*(1+cos(pi*p)) — same
    #: endpoints and the same lambda_base_start/2 area, so the total base-loss
    #: dose is unchanged and only its timing moves: held longer early, then a
    #: zero-slope hand-off to the pure final objective instead of a kink.
    lambda_base_decay_type: Literal["linear", "cosine"] = "linear"
    #: Normalize the Domino gradient by the all-reduced token denominator
    #: instead of averaging the per-rank mean losses. Data-parallel ranks
    #: carry different valid-token counts, so the default rank-mean weighting
    #: over-weights the small ranks; with this on, the trainer backpropagates
    #: the local numerator and rescales by ``world_size / global_denominator``
    #: (exact global token mean, identical to the dflash/mtp loss_terms path).
    #: Domino only; off by default so pre-existing runs keep their weighting.
    global_loss_denominator: bool = False
    #: Domino objective: CE/L1(TV) mixing for the base and the corrected
    #: (GRU-suffix) logits. Each toggle selects the objective for that path:
    #: with the toggle on the path minimizes ``ce_alpha * CE + l1_alpha * L1``
    #: (L1 is the DSpark-style 2x total variation against the captured target
    #: distribution), and with the toggle off it minimizes plain CE with weight
    #: 1. The alphas therefore mix CE and TV rather than scaling CE globally;
    #: the default ``domino_l1_loss_alpha=0.0`` keeps the historical CE-only
    #: objective for every toggle and alpha combination.
    domino_ce_loss_alpha: float = Field(default=1.0, ge=0.0)
    domino_l1_loss_alpha: float = Field(default=0.0, ge=0.0)
    domino_base_tv_loss: bool = False
    domino_final_tv_loss: bool = False
    dspark_ce_loss_alpha: float = 0.1
    dspark_l1_loss_alpha: float = 0.9
    dspark_confidence_head_alpha: float = 1.0

    @property
    def domino_l1_enabled(self) -> bool:
        """Whether the Domino objective consumes the captured target distribution.

        The teacher tensor (``target_last_hidden_states``) is optional for
        Domino, so online capture only requests the ``last_hidden`` artifact
        when this is true. A CE-only run therefore stays compatible with a
        capture server that never produced that artifact.
        """

        return self.domino_l1_loss_alpha > 0.0 and (
            self.domino_base_tv_loss or self.domino_final_tv_loss
        )

    #: P-EAGLE COD sampling/model knobs.
    num_depths: int = Field(default=8, gt=0)
    down_sample_ratio: float = 0.8
    down_sample_ratio_min: float = 0.2
    norm_before_residual: Optional[bool] = None
    save_interval: int = Field(default=0, ge=0)
    #: Run a full evaluation pass every N optimizer steps (0 = disabled).
    eval_interval: int = Field(default=0, ge=0)
    log_interval: int = Field(default=50, gt=0)
    #: CheckpointManager rotation: keep the newest N checkpoints (0 = keep all).
    max_checkpoints: int = Field(default=0, ge=0)
    #: Offline EAGLE3 teacher projection without materializing full-vocab fp32
    #: logits. Exact, but trades additional head passes for lower peak memory.
    compact_teacher: bool = False
    compact_teacher_chunk_size: Optional[int] = Field(default=None, gt=0)
    #: resume target: a checkpoint dir / file:// URI / run root.
    resume_from: Optional[str] = None
    #: ``all`` is an offline colocated run. Online runs launch producer and
    #: consumer as separate ``specforge train`` processes with the same config
    #: and different roles.
    role: Literal["auto", "all", "producer", "consumer"] = "all"
    seed: int = 42
    #: Deterministic online prompt ordering. ``None`` preserves the historical
    #: behavior of using the run RNG seed for both model and prompt sampling.
    prompt_seed: Optional[int] = None

    @model_validator(mode="after")
    def _validate_training_shape(self):
        if not 0.0 <= self.dpace_alpha <= 1.0:
            raise ValueError("training.dpace_alpha must be in [0, 1]")
        if not 0.0 < self.down_sample_ratio <= 1.0:
            raise ValueError("training.down_sample_ratio must be in (0, 1]")
        if not 0.0 < self.down_sample_ratio_min <= self.down_sample_ratio:
            raise ValueError(
                "training.down_sample_ratio_min must be in "
                "(0, training.down_sample_ratio]"
            )
        sp_size = self.sp_ulysses_size * self.sp_ring_size
        if self.attention_backend == "usp":
            if self.batch_size != 1:
                raise ValueError(
                    "USP attention currently requires training.batch_size=1"
                )
            if sp_size <= 1:
                raise ValueError(
                    "USP attention requires sp_ulysses_size * sp_ring_size > 1"
                )
        elif sp_size != 1:
            raise ValueError(
                "training.sp_ulysses_size/sp_ring_size require "
                "training.attention_backend=usp"
            )
        return self


def migrate_legacy_config(values: dict) -> dict:
    """Translate legacy deployment keys before constructing the domain config.

    Compatibility exists only at this raw loader boundary. The returned domain
    model never projects canonical deployment state back into ``training``.
    """

    if not isinstance(values, dict):
        return values
    raw = copy.deepcopy(values)
    training = raw.get("training")
    if not isinstance(training, dict):
        return raw

    has_legacy_mode = "deployment_mode" in training
    has_legacy_urls = "server_urls" in training
    has_legacy_database = "metadata_db_path" in training
    if not (has_legacy_mode or has_legacy_urls or has_legacy_database):
        return raw

    legacy_mode = training.pop("deployment_mode", None)
    legacy_urls = training.pop("server_urls", None)
    legacy_database = training.pop("metadata_db_path", None)
    deployment = raw.setdefault("deployment", {})
    if not isinstance(deployment, dict):
        return raw

    canonical_mode = deployment.get("mode")
    if legacy_mode is not None:
        if canonical_mode is not None and canonical_mode != legacy_mode:
            raise ValueError(
                "deployment.mode conflicts with legacy training.deployment_mode"
            )
        deployment["mode"] = legacy_mode
    elif canonical_mode is None and (legacy_urls or legacy_database):
        deployment["mode"] = "disaggregated"

    if legacy_urls is not None or legacy_database is not None:
        disaggregated = deployment.setdefault("disaggregated", {})
        if not isinstance(disaggregated, dict):
            return raw
        if legacy_urls is not None:
            canonical_urls = disaggregated.get("server_urls")
            if canonical_urls is not None and canonical_urls != legacy_urls:
                raise ValueError(
                    "deployment.disaggregated.server_urls conflicts with legacy "
                    "training.server_urls"
                )
            disaggregated["server_urls"] = legacy_urls
        if legacy_database:
            if os.path.basename(legacy_database) != "consumer.sqlite":
                raise ValueError(
                    "legacy training.metadata_db_path must end in consumer.sqlite; "
                    "use deployment.disaggregated.consumer_state_dir instead"
                )
            state_dir = os.path.dirname(legacy_database) or "."
            canonical_state_dir = disaggregated.get("consumer_state_dir")
            if canonical_state_dir is not None and canonical_state_dir != state_dir:
                raise ValueError(
                    "deployment.disaggregated.consumer_state_dir conflicts with "
                    "legacy training.metadata_db_path"
                )
            disaggregated["consumer_state_dir"] = state_dir
    return raw


class Config(StrictConfigModel):
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    run_id: str = "specforge-run"
    output_dir: str = "./output"

    @model_validator(mode="before")
    @classmethod
    def _default_role_for_deployment(cls, values):
        """Resolve the process-role default from the canonical topology."""
        if not isinstance(values, dict):
            return values
        raw = dict(values)
        deployment = dict(raw.get("deployment") or {})
        training = dict(raw.get("training") or {})
        mode = deployment.get("mode", "local_colocated")
        training.setdefault("role", "auto" if mode == "disaggregated" else "all")
        raw["training"] = training
        return raw

    @model_validator(mode="after")
    def _validate_run_structure(self):
        """Validate topology and cross-field shape without resolving algorithms."""
        mode = self.mode
        deployment = self.deployment.mode
        role = self.training.role

        if mode == "online" and deployment != "disaggregated":
            raise ValueError(
                "online training requires deployment.mode=disaggregated; "
                "colocated online training is no longer supported"
            )
        if mode == "online" and self.model.target_backend != "sglang":
            raise ValueError(
                "online training uses an external SGLang capture server and "
                "requires model.target_backend=sglang"
            )
        if role != "all" and deployment != "disaggregated":
            raise ValueError(
                "training.role=auto/producer/consumer requires "
                "deployment.mode=disaggregated"
            )
        if deployment == "disaggregated" and role == "all":
            raise ValueError(
                "deployment.mode=disaggregated requires "
                "training.role=auto, producer, or consumer"
            )

        if (
            self.model.draft_checkpoint_path is not None
            and self.training.resume_from is not None
        ):
            raise ValueError(
                "model.draft_checkpoint_path (weights-only warm start) and "
                "training.resume_from (full resume) are mutually exclusive"
            )
        if self.training.role == "producer" and self.profiling.enabled:
            raise ValueError(
                "profiling.enabled applies to trainer roles, not a capture-only "
                "producer"
            )
        if self.data.eval_data_path:
            raise ValueError(
                "data.eval_data_path is unsupported; online evaluation is not "
                "supported by the server-only capture path"
            )
        has_eval_source = bool(self.data.eval_hidden_states_path)
        has_eval_interval = self.training.eval_interval > 0
        if has_eval_source != has_eval_interval:
            raise ValueError(
                "an eval data source and training.eval_interval must be "
                "configured together"
            )
        if self.data.eval_hidden_states_path and mode != "offline":
            raise ValueError(
                "data.eval_hidden_states_path requires an offline training data source"
            )
        if (
            not self.training.compact_teacher
            and self.training.compact_teacher_chunk_size is not None
        ):
            raise ValueError(
                "training.compact_teacher_chunk_size requires "
                "training.compact_teacher=true"
            )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and self.deployment.disaggregated is not None
            and self.deployment.disaggregated.backend != "mooncake"
        ):
            raise ValueError(
                "online disaggregated training requires "
                "deployment.disaggregated.backend=mooncake"
            )
        managed_local = (
            self.deployment.disaggregated.managed_local
            if self.deployment.disaggregated is not None
            else None
        )
        consumer_state_dir = (
            self.deployment.disaggregated.consumer_state_dir
            if self.deployment.disaggregated is not None
            else None
        )
        inbox_server_url = (
            self.deployment.disaggregated.inbox_server_url
            if self.deployment.disaggregated is not None
            else None
        )
        if consumer_state_dir is not None:
            if mode != "online" or deployment != "disaggregated":
                raise ValueError(
                    "deployment.disaggregated.consumer_state_dir is valid only "
                    "for online disaggregated training"
                )
        if inbox_server_url is not None:
            if mode != "online" or deployment != "disaggregated":
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url is valid only "
                    "for online disaggregated training"
                )
            if self.deployment.trainer.nnodes < 2:
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url requires a "
                    "multi-node trainer"
                )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and managed_local is None
            and self.deployment.trainer.nnodes > 1
            and consumer_state_dir is None
        ):
            raise ValueError(
                "multi-node online consumers require an explicit node-local "
                "deployment.disaggregated.consumer_state_dir for SQLite/WAL"
            )
        if managed_local is not None:
            if mode != "online":
                raise ValueError("managed_local supports online capture only")
            if self.deployment.trainer.nnodes != 1:
                raise ValueError("managed_local requires deployment.trainer.nnodes=1")
            if self.training.role != "auto":
                raise ValueError(
                    "managed_local requires the persisted training role to be auto"
                )
            if self.training.resume_from is not None:
                raise ValueError("managed_local does not support resume")
            minimum_context_length = (
                self.data.max_length + SGLANG_CAPTURE_CONTEXT_HEADROOM
            )
            if (
                self.model.sglang_context_length is not None
                and self.model.sglang_context_length < minimum_context_length
            ):
                raise ValueError(
                    "managed_local model.sglang_context_length must be at least "
                    "data.max_length + "
                    f"{SGLANG_CAPTURE_CONTEXT_HEADROOM} for SGLang capture "
                    "request headroom "
                    f"({minimum_context_length})"
                )
            unsupported_dp_options = [
                name
                for name in (
                    "sglang_enable_dp_attention",
                    "sglang_enable_dp_lm_head",
                )
                if getattr(self.model, name)
            ]
            if unsupported_dp_options:
                raise ValueError(
                    "managed_local capture servers do not support SGLang DP "
                    f"options: {unsupported_dp_options}"
                )
            if (
                len(managed_local.trainer_cuda_visible_devices)
                != self.deployment.trainer.nproc_per_node
            ):
                raise ValueError(
                    "managed_local trainer_cuda_visible_devices count must equal "
                    "deployment.trainer.nproc_per_node"
                )
            ep_size = self.model.sglang_ep_size
            incompatible_tp_sizes = sorted(
                {
                    server.tp_size
                    for server in managed_local.capture_servers
                    if ep_size > server.tp_size or server.tp_size % ep_size
                }
            )
            if incompatible_tp_sizes:
                raise ValueError(
                    "model.sglang_ep_size must be no larger than and evenly "
                    "divide every managed capture-server tp_size; incompatible "
                    f"tp sizes: {incompatible_tp_sizes}"
                )
        if self.training.role == "producer" and self.training.resume_from is not None:
            raise ValueError("training.resume_from is valid only for a trainer role")
        if self.training.attention_backend == "usp":
            if mode != "offline":
                raise ValueError("USP attention currently requires offline features")
        if mode == "offline" and self.training.tp_size != 1:
            raise ValueError(
                "offline feature consumers do not implement trainer tensor "
                "parallelism; keep training.tp_size=1 so every non-SP rank "
                "receives its own data shard"
            )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and (
                self.training.tp_size != 1
                or self.training.sp_ulysses_size != 1
                or self.training.sp_ring_size != 1
            )
        ):
            raise ValueError(
                "the disaggregated online consumer uses every trainer rank for "
                "data parallelism; configure target TP on the external server and "
                "keep training.tp_size/sp sizes at 1"
            )
        return self

    @property
    def mode(self) -> str:
        return "offline" if self.data.hidden_states_path else "online"

    def validate_world_size(self, world_size: int) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        tp_size = self.training.tp_size
        sp_size = self.training.sp_ulysses_size * self.training.sp_ring_size
        if world_size % tp_size:
            raise ValueError(
                f"world_size={world_size} must be divisible by "
                f"training.tp_size={tp_size}"
            )
        if world_size % sp_size:
            raise ValueError(
                f"world_size={world_size} must be divisible by draft sequence "
                f"parallel size {sp_size} "
                "(sp_ulysses_size * sp_ring_size)"
            )

    @classmethod
    def from_file(cls, path: str) -> "Config":
        with open(path, "r") as f:
            if path.endswith((".yaml", ".yml")):
                import yaml

                raw = yaml.safe_load(f)
            else:
                raw = json.load(f)
        return cls.model_validate(migrate_legacy_config(raw))


def apply_overrides(config: Config, overrides: List[str]) -> Config:
    """Apply dotted ``section.field=value`` overrides, re-validating the result."""
    raw = config.model_dump()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form path=value")
        path, value = item.split("=", 1)
        node = raw
        keys = path.split(".")
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                raise ValueError(f"override path {path!r} does not exist")
            node = node[key]
        if keys[-1] not in node:
            raise ValueError(f"override path {path!r} does not exist")
        current = node[keys[-1]]
        if isinstance(current, (dict, list)) and value.lstrip().startswith(("[", "{")):
            import yaml

            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"override {path!r} contains an invalid structured value"
                ) from exc
        node[keys[-1]] = value  # pydantic coerces scalars on re-validation
    return Config.model_validate(raw)


def load_config(path: str, overrides: Optional[List[str]] = None) -> Config:
    config = Config.from_file(path)
    if overrides:
        config = apply_overrides(config, overrides)
    return config


__all__ = [
    "ModelConfig",
    "DataConfig",
    "TrackingConfig",
    "ProfilingConfig",
    "RuntimeConfig",
    "TrainerDeploymentConfig",
    "ManagedLocalMooncakeConfig",
    "ManagedLocalCaptureServerConfig",
    "ManagedLocalStackConfig",
    "DisaggregatedDeploymentConfig",
    "DeploymentConfig",
    "TrainingConfig",
    "Config",
    "migrate_legacy_config",
    "load_config",
    "apply_overrides",
]
