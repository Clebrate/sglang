"""Fixed GR page/ancestry inputs for the native beam graph input contract."""

import logging

import torch
import triton
import triton.language as tl


logger = logging.getLogger(__name__)


@triton.jit(
    do_not_specialize=[
        "context_len",
        "history_len",
        "context_stride",
        "beam_step_stride",
        "beam_page_stride",
        "ancestor_beam_stride",
        "ancestor_step_stride",
    ]
)
def _load_gr_graph_inputs(
    Context,
    BeamPages,
    Ancestors,
    Packed,
    context_len,
    history_len,
    context_stride,
    beam_step_stride,
    beam_page_stride,
    ancestor_beam_stride,
    ancestor_step_stride,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    CONTEXT_PAGES: tl.constexpr,
    HISTORY_CAPACITY: tl.constexpr,
    PAGES_PER_STEP: tl.constexpr,
    ADDRESS_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_context = index < CONTEXT_PAGES
    context = tl.load(
        Context + index * context_stride,
        mask=in_context & (index < tl.cdiv(context_len, PAGE)),
        other=0,
    ).to(tl.int64)

    beam_index = index - CONTEXT_PAGES
    beam_step = beam_index // PAGES_PER_STEP
    beam_page = beam_index % PAGES_PER_STEP
    in_beam = (beam_index >= 0) & (beam_index < HISTORY_CAPACITY * PAGES_PER_STEP)
    page = tl.load(
        BeamPages + beam_step * beam_step_stride + beam_page * beam_page_stride,
        mask=in_beam & (beam_step < history_len),
        other=0,
    ).to(tl.int64)

    ancestor_index = beam_index - HISTORY_CAPACITY * PAGES_PER_STEP
    step = ancestor_index // WIDTH
    beam = ancestor_index % WIDTH
    in_ancestry = (ancestor_index >= 0) & (index < ADDRESS_COUNT)
    ancestor = tl.load(
        Ancestors + beam * ancestor_beam_stride + step * ancestor_step_stride,
        mask=in_ancestry & (step < history_len),
        other=0,
    ).to(tl.int64)

    addresses = Packed.to(tl.pointer_type(tl.int64))
    value = tl.where(in_context, context, tl.where(in_beam, page, ancestor))
    tl.store(addresses + index, value, mask=index < ADDRESS_COUNT)
    if tl.program_id(0) == 0:
        lengths = (Packed + ADDRESS_COUNT * 8).to(tl.pointer_type(tl.int32))
        component = tl.arange(0, 2)
        tl.store(
            lengths + component, tl.where(component == 0, context_len, history_len)
        )


class GRPagedBeamGraphInputs:
    """One fixed group; only integer addressing metadata is copied at replay.

    Page IDs and ancestry columns retain the production GR kernel protocol.
    The buffer contains int64 context pages, beam pages and beam-coalesced
    ancestry, followed by two int32 runtime lengths. Actual K/V is never moved.
    """

    @classmethod
    def create(cls, model_runner, *, max_rows):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
            FixedWidthSharedContextInput,
        )
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )

        width = FixedWidthSharedContextInput._read_beam_width()
        capacity = FixedWidthSharedContextInput._read_new_token_capacity(
            model_runner.model_config
        )
        if width is None or capacity is None:
            logger.warning(
                "GR beam graphs require fixed width and new-token capacity; "
                "GR beam requests run eagerly with this runner."
            )
            return None
        capture_bs, _ = get_batch_sizes_to_capture(
            model_runner,
            1,
            gathered_buffer_required=any(
                BeamDecodeCudaGraphRunner.decode_graph_gather_requirements(model_runner)
            ),
        )
        if width > max_rows or width not in capture_bs:
            logger.warning(
                "GR beam width %d is not in decode capture sizes %s; "
                "GR beam requests run eagerly with this runner.",
                width,
                capture_bs,
            )
            return None
        return cls(model_runner.attn_backend, width, capacity - 1)

    def __init__(self, backend, beam_width, max_history_len):
        from sglang.srt.layers.attention.gr_paged_backend import _DecodeMetadata

        self.backend = backend
        self.beam_width = beam_width
        self.max_history_len = max_history_len
        self.page_size = backend.page_size
        self.max_context_len = backend.req_to_token_pool.max_context_len
        if min(beam_width, max_history_len, self.page_size, self.max_context_len) <= 0:
            raise ValueError("GR beam graph dimensions must be positive")
        self.context_capacity = triton.cdiv(self.max_context_len, self.page_size)
        self.pages_per_step = triton.cdiv(beam_width, self.page_size)
        beam_count = max_history_len * self.pages_per_step
        ancestor_count = beam_width * max_history_len
        self.address_count = self.context_capacity + beam_count + ancestor_count
        self.buffer = torch.empty(
            self.address_count * 8 + 8,
            dtype=torch.uint8,
            device=backend.req_to_token_pool.req_to_token.device,
        )
        addresses = self.buffer[: self.address_count * 8].view(torch.int64)
        pages = addresses[: self.context_capacity].view(1, self.context_capacity)
        beam_end = self.context_capacity + beam_count
        beam_pages = addresses[self.context_capacity : beam_end].view(
            1, max_history_len, self.pages_per_step
        )
        ancestors = addresses[beam_end:].as_strided(
            (1, beam_width, max_history_len),
            (beam_width * max_history_len, 1, beam_width),
        )
        lengths = self.buffer[self.address_count * 8 :].view(torch.int32)
        self.snapshot = _DecodeMetadata(
            page_size=self.page_size,
            beam_width=beam_width,
            decode_views=(pages, beam_pages, ancestors),
            context_lens=lengths[:1],
            history_lens=lengths[1:],
        )

    def can_capture(self, size):
        return size == self.beam_width

    def prepare_capture_inputs(self, size):
        if not self.can_capture(size):
            raise ValueError("GR beam graph requires its exact fixed width")
        self.buffer.zero_()
        self.snapshot.context_lens.fill_(1)
        return self.snapshot

    def can_replay(self, meta, *, graph_size):
        if meta is None or graph_size != self.beam_width:
            return False
        history_len = meta.step + 1
        return (
            meta.page_size == self.page_size
            and meta.beam_width == self.beam_width
            and 0 < meta.context_len <= self.max_context_len
            and 0 < history_len <= self.max_history_len
            and meta.context_pages.ndim == 1
            and meta.context_pages.numel()
            >= triton.cdiv(meta.context_len, self.page_size)
            and meta.beam_pages.ndim == 2
            and meta.beam_pages.shape[0] >= history_len
            and meta.beam_pages.shape[1] >= self.pages_per_step
            and meta.topk_indices.ndim == 2
            and meta.topk_indices.shape[0] == self.beam_width
            and meta.topk_indices.shape[1] >= history_len
        )

    def load_replay_inputs(self, meta):
        if not self.can_replay(meta, graph_size=self.beam_width):
            raise ValueError("GR metadata exceeds the fixed beam graph input capacity")
        _load_gr_graph_inputs[(triton.cdiv(self.address_count, 256),)](
            meta.context_pages,
            meta.beam_pages,
            meta.topk_indices,
            self.buffer,
            meta.context_len,
            meta.step + 1,
            meta.context_pages.stride(0),
            *meta.beam_pages.stride(),
            *meta.topk_indices.stride(),
            self.page_size,
            self.beam_width,
            self.context_capacity,
            self.max_history_len,
            self.pages_per_step,
            self.address_count,
            256,
            num_warps=4,
        )
        self.backend.bind_beam_graph_inputs(self.snapshot, source=meta)
        return self.snapshot
