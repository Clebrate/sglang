"""GR attention over paged context and a group-owned beam arena.

Prefill reuses FA4; Hopper and SM120 BF16 decode use CuTe paged operators.
Context plus selected ancestry is one softmax domain during decode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.utils.device import async_h2d, is_pin_memory_available

# Select once per worker, outside the decode hot path.
_device_capability = (
    torch.cuda.get_device_capability() if torch.cuda.is_available() else None
)
if _device_capability == (12, 0):
    from sglang.kernels.ops.attention.gr_paged_decode_attention_sm120 import (
        gr_paged_decode_attention,
    )
else:
    from sglang.kernels.ops.attention.gr_paged_decode_attention import (
        gr_paged_decode_attention,
    )

if TYPE_CHECKING:
    from sglang.srt.beam_search.paged_kv import GRPagedForwardMetadata


@dataclass(frozen=True)
class _PrefillMetadata:
    context_pages: torch.Tensor
    context_len: int
    prefix_len: int
    prefill_page_size: int
    block_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor


@dataclass
class _DecodeMetadata:
    page_size: int
    beam_width: int
    decode_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    decode_workspace: dict = field(default_factory=dict)


def _context_locations(pages, length, page_size):
    positions = torch.arange(length, device=pages.device, dtype=torch.int64)
    return pages[positions // page_size].long() * page_size + positions % page_size


def _torch_attention(q, k, v, scale, *, query_offset=None, query_block_size=32):
    """FP32 QK/softmax/PV with local-head GQA and model-dtype output.

    Shapes are tokens x local heads x head dimension. Processing one KV head's
    GQA group at a time keeps GEMM geometry independent of TP size.
    query_offset supplies absolute causal positions for prefix extension;
    None means all supplied keys are legal (ancestry-filtered beam decode).
    """
    q_heads, kv_heads = q.shape[1], k.shape[1]
    if q_heads % kv_heads or k.shape[1] != v.shape[1]:
        raise ValueError("gr_paged requires integral local Q/KV head grouping")
    groups = q_heads // kv_heads
    result = q.new_empty((q.shape[0], q_heads, v.shape[-1]))
    key_positions = torch.arange(k.shape[0], device=q.device)
    for head in range(kv_heads):
        key = k[:, head].float().transpose(0, 1)
        value = v[:, head].float()
        head_slice = slice(head * groups, (head + 1) * groups)
        for start in range(0, q.shape[0], query_block_size):
            end = min(start + query_block_size, q.shape[0])
            query = q[start:end, head_slice].float().transpose(0, 1)
            logits = torch.matmul(query, key) * scale
            if query_offset is not None:
                query_positions = torch.arange(
                    query_offset + start, query_offset + end, device=q.device
                )
                logits.masked_fill_(
                    key_positions[None, :] > query_positions[:, None], -torch.inf
                )
            output = torch.matmul(torch.softmax(logits, dim=-1), value)
            result[start:end, head_slice] = output.transpose(0, 1).to(q.dtype)
    return result


def torch_prefill_attention(
    q, key_pool, value_pool, context_pages, context_len, page_size, prefix_len, scale
):
    """Read paged context in logical order and apply offset causality."""
    locations = _context_locations(context_pages, context_len, page_size)
    return _torch_attention(
        q, key_pool[locations], value_pool[locations], scale, query_offset=prefix_len
    )


def torch_decode_attention(
    q, key_pool, value_pool, metadata: GRPagedForwardMetadata, scale
):
    """Read context + ancestry, including this step's just-written token.

    A native replacement can consume the same context/beam pages and
    topk_indices directly; this POC gathers exactly those legal keys.
    """
    context_locations = _context_locations(
        metadata.context_pages, metadata.context_len, metadata.page_size
    )
    context_k = key_pool[context_locations].float()
    context_v = value_pool[context_locations].float()
    beam_locations = metadata.beam_locations()
    result = q.new_empty((q.shape[0], q.shape[1], value_pool.shape[-1]))
    for beam in range(metadata.beam_width):
        key = torch.cat((context_k, key_pool[beam_locations[beam]].float()), dim=0)
        value = torch.cat((context_v, value_pool[beam_locations[beam]].float()), dim=0)
        result[beam : beam + 1] = _torch_attention(
            q[beam : beam + 1], key, value, scale
        )
    return result


def validate_gr_paged_configuration(config):
    """One startup guard for the explicitly bounded GR backend."""
    required = {
        "enable_gr": True,
        "attention_backend": "gr_paged",
        "chunked_prefill_size": -1,
    }
    for name, expected in required.items():
        if config.get(name) != expected:
            raise ValueError(f"gr_paged requires {name}={expected!r}")
    if config.get("cuda_graph_backend_decode") not in ("disabled", "full"):
        raise ValueError("gr_paged requires decode Graph disabled or full")
    if config.get("cuda_graph_backend_prefill") not in ("disabled", "breakable"):
        raise ValueError("gr_paged requires prefill Graph disabled or breakable")
    if config.get("tp_size", 1) not in (1, 2, 4):
        raise ValueError("gr_paged currently supports TP=1, 2 or 4")
    if not isinstance(config.get("page_size"), int) or config["page_size"] <= 0:
        raise ValueError("gr_paged requires a positive integer page_size")
    for name in ("pp_size", "dp_size", "attn_dp_size", "attn_cp_size", "dcp_size"):
        if config.get(name, 1) != 1:
            raise ValueError(f"gr_paged requires {name}=1")
    for name in (
        "quantization",
        "speculative_algorithm",
        "enable_torch_compile",
        "enable_lora",
        "enable_layernorm_sp",
        "enable_hierarchical_cache",
        "enable_unified_memory",
        "enable_deterministic_inference",
        "enable_page_major_kv_layout",
        "enable_session_radix_cache",
        "enable_unified_cache_external_linker",
        "enable_prefill_cp",
        "enable_mixed_chunk",
        "enable_priority_scheduling",
    ):
        if config.get(name):
            raise ValueError(f"gr_paged does not support {name}")
    for name in ("prefill_attention_backend", "decode_attention_backend"):
        if config.get(name) not in (None, "gr_paged"):
            raise ValueError(f"gr_paged requires {name}=gr_paged")


class GRPagedAttentionBackend(AttentionBackend):
    """Ordinary SGLang backend; owns compute scratch, never KV allocations."""

    _cuda_graph_metadata = None

    def __init__(self, runner):
        super().__init__()
        config = runner.server_args.resolved_dict()
        validate_gr_paged_configuration(config)
        self.req_to_token_pool = runner.req_to_token_pool
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.page_size = runner.page_size
        self.data_type = runner.dtype
        self.kv_cache_dtype = runner.kv_cache_dtype
        if self.data_type != torch.bfloat16 or self.kv_cache_dtype != torch.bfloat16:
            raise ValueError("gr_paged currently requires BF16 model and KV")
        if (
            type(self.token_to_kv_pool) is not MHATokenToKVPool
            or self.token_to_kv_pool.kv_cache_layout != "nhd"
        ):
            raise ValueError("gr_paged requires the plain static NHD MHA KV pool")
        if config.get("tp_size", 1) > runner.model_config.get_num_kv_heads(1):
            raise ValueError("gr_paged requires head-sharded KV (TP <= KV heads)")
        if self.token_to_kv_pool.page_size != self.page_size:
            raise ValueError("gr_paged backend and KV pool page sizes must agree")
        torch.backends.cuda.matmul.allow_tf32 = False

    @property
    def requires_eager_metadata(self):
        return True

    def shared_read_ends(self, forward_mode):
        # Native graph inputs are snapshots. GR state fences ancestry reads,
        # context checkpointing and retirement after the later beam selection.
        if forward_mode.is_decode():
            return SharedReadEnds.IN_REPLAY
        return SharedReadEnds.UNKNOWN

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        capacity = self.req_to_token_pool.max_context_len
        device = self.req_to_token_pool.req_to_token.device
        # All captured row buckets share these buffers. Only their views differ.
        self._cuda_graph_pages = torch.zeros(
            (1, (capacity + self.page_size - 1) // self.page_size),
            dtype=torch.int64,
            device=device,
        )
        self._cuda_graph_beam_pages = torch.zeros(
            (1, capacity, (max_bs + self.page_size - 1) // self.page_size),
            dtype=torch.int64,
            device=device,
        )
        self._cuda_graph_ancestors = torch.zeros(
            (1, capacity, max_bs), dtype=torch.int64, device=device
        ).transpose(1, 2)
        self._cuda_graph_lengths = torch.ones(2, dtype=torch.int32, device=device)
        self._cuda_graph_metadata = {}

    def init_dummy_forward_metadata(self, batch):
        if self._cuda_graph_metadata is None:
            self.init_cuda_graph_state(batch.batch_size, batch.batch_size)
        self.init_forward_metadata_out_graph(batch, in_capture=True)

    def init_forward_metadata_out_graph(self, batch, in_capture=False):
        if not batch.forward_mode.is_decode():
            return self.init_forward_metadata(batch)
        bs = batch.batch_size
        metadata = self._cuda_graph_metadata
        if bs > self._cuda_graph_ancestors.shape[1]:
            raise ValueError("GR beam width exceeds the decode graph capacity")
        if bs not in metadata:
            metadata[bs] = _DecodeMetadata(
                page_size=self.page_size,
                beam_width=bs,
                decode_views=(
                    self._cuda_graph_pages,
                    self._cuda_graph_beam_pages[
                        :, :, : (bs + self.page_size - 1) // self.page_size
                    ],
                    self._cuda_graph_ancestors[:, :bs],
                ),
            )
        if in_capture:
            self._cuda_graph_lengths.fill_(1)
            self._cuda_graph_lengths[1] = 0
            self._cuda_graph_pages[0, 0] = 0
            self._cuda_graph_beam_pages[0, 0, 0] = 0
            self._cuda_graph_ancestors[0, :bs, 0].zero_()
        else:
            meta = batch.gr_paged_metadata
            if meta is None or meta.page_size != self.page_size:
                raise ValueError("gr_paged decode requires matching GR page metadata")
            history_len = meta.step + 1
            width = meta.beam_width
            pages, beam_pages, ancestors = metadata[bs].decode_views
            if (
                width > bs
                or history_len > ancestors.shape[2]
                or meta.context_len > self.req_to_token_pool.max_context_len
            ):
                raise ValueError("GR metadata exceeds the decode graph capacity")
            pages[0, : meta.context_pages.numel()].copy_(meta.context_pages)
            beam_pages[0, :history_len, : meta.beam_pages.shape[1]].copy_(
                meta.beam_pages[:history_len]
            )
            ancestors[0, :width, :history_len].copy_(meta.topk_indices)
            if width < bs:
                ancestors[0, width:, :history_len].zero_()
            pin = is_pin_memory_available(pages.device)
            self._cuda_graph_lengths.copy_(
                torch.tensor(
                    [meta.context_len, history_len], dtype=torch.int32, pin_memory=pin
                ),
                non_blocking=pin,
            )
        self.forward_metadata = metadata[bs]
        self.context_lens = self._cuda_graph_lengths[:1]
        self.history_lens = self._cuda_graph_lengths[1:]

    def init_forward_metadata(self, batch):
        if batch.forward_mode.is_decode():
            meta = batch.gr_paged_metadata
            if meta is None or meta.page_size != self.page_size:
                raise ValueError("gr_paged decode requires matching GR page metadata")
            self.forward_metadata = meta
            self.context_lens = async_h2d(
                [meta.context_len],
                dtype=torch.int32,
                device=meta.context_pages.device,
            )
            self.history_lens = async_h2d(
                [meta.step + 1],
                dtype=torch.int32,
                device=meta.context_pages.device,
            )
        elif batch.forward_mode.is_extend() and not batch.forward_mode.is_mixed():
            if len(batch.extend_seq_lens_cpu) != 1:
                raise ValueError("gr_paged supports one admitted GR group per batch")
            prefix = batch.extend_prefix_lens_cpu[0]
            query_len = batch.extend_seq_lens_cpu[0]
            context_len = prefix + query_len
            if context_len < 1 or query_len < 1:
                raise ValueError("gr_paged requires a nonempty prefill suffix")
            pages = (
                self.req_to_token_pool.req_to_token[
                    batch.req_pool_indices[:1], : context_len : self.page_size
                ].squeeze(0)
                // self.page_size
            )
            # Subdivide allocator pages into zero-copy prefill KV views.
            prefill_page_size = gcd(self.page_size, 64)
            ratio = self.page_size // prefill_page_size
            block_table = pages.unsqueeze(0).to(torch.int32)
            if ratio > 1:
                offsets = torch.arange(ratio, dtype=torch.int32, device=pages.device)
                block_table = (block_table[..., None] * ratio + offsets).flatten(1)
            self.forward_metadata = _PrefillMetadata(
                context_pages=pages,
                context_len=context_len,
                prefix_len=prefix,
                prefill_page_size=prefill_page_size,
                block_table=block_table,
                cache_seqlens=async_h2d(
                    [context_len], dtype=torch.int32, device=pages.device
                ),
                cu_seqlens_q=async_h2d(
                    [0, query_len], dtype=torch.int32, device=pages.device
                ),
            )
        elif not batch.forward_mode.is_idle():
            raise ValueError("gr_paged supports prefill and decode only")

    def _write_kv(self, k, v, layer, batch, save_kv_cache):
        if layer.is_cross_attention or layer.logit_cap or layer.sliding_window_size > 0:
            raise ValueError("gr_paged requires ordinary cached self-attention Q/K/V")
        # Native Qwen can fuse RoPE with the write to batch.out_cache_loc.
        # In that case both prefill and decode read the already populated pool.
        if save_kv_cache:
            if k is None or v is None:
                raise ValueError("gr_paged KV writes require both K and V")
            self.token_to_kv_pool.set_kv_buffer(
                layer, KVWriteLoc.for_layer(batch, layer), k, v
            )

    def forward_extend(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        self._write_kv(k, v, layer, batch, save_kv_cache)
        key_pool, value_pool = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        query = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        out = getattr(batch, "_attn_output", None)
        if out is not None:
            out = out.view(-1, layer.tp_q_head_num, layer.head_dim)
        output = self._prefill_attention(
            query, key_pool, value_pool, self.forward_metadata, layer.scaling, out=out
        )
        return output.reshape(q.shape[0], -1)

    def _prefill_attention(self, q, key_pool, value_pool, meta, scale, out=None):
        kv_heads, head_dim = key_pool.shape[-2:]
        page_size = meta.prefill_page_size
        return flash_attn_varlen_func(
            q=q,
            k=paged_kv_view(key_pool, page_size, kv_heads, head_dim),
            v=paged_kv_view(value_pool, page_size, kv_heads, head_dim),
            page_table=meta.block_table,
            seqused_k=meta.cache_seqlens,
            cu_seqlens_q=meta.cu_seqlens_q,
            max_seqlen_q=q.shape[0],
            max_seqlen_k=meta.context_len,
            softmax_scale=scale,
            causal=True,
            num_splits=0,
            return_softmax_lse=False,
            out=out,
        )

    def forward_decode(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        self._write_kv(k, v, layer, batch, save_kv_cache)
        key_pool, value_pool = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        query = q.reshape(
            1,
            self.forward_metadata.beam_width,
            layer.tp_q_head_num,
            layer.head_dim,
        )
        output = self._decode_attention(
            query, key_pool, value_pool, self.forward_metadata, layer.scaling
        )
        return output.reshape(q.shape[0], -1)

    def _decode_attention(self, q, key_pool, value_pool, meta, scale):
        context_pages, beam_pages, ancestor_columns = meta.decode_views
        return gr_paged_decode_attention(
            q=q,
            key_pool=key_pool,
            value_pool=value_pool,
            context_pages=context_pages,
            beam_pages=beam_pages,
            ancestor_columns=ancestor_columns,
            context_lens=self.context_lens,
            history_lens=self.history_lens,
            page_size=meta.page_size,
            scale=scale,
            _workspace=meta.decode_workspace,
        )
