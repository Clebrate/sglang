"""Paged addressing, offset causality, ancestry isolation and local-head TP."""

import unittest
from dataclasses import replace
from math import gcd
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.flash_attention_v4 import (
    flash_attn_with_kvcache,
    is_flash_attention_v4_available,
)
from sglang.kernels.ops.attention.gr_paged_decode_attention import (
    gr_paged_decode_attention,
)
from sglang.srt.beam_search.paged_kv import (
    GRPagedBatchMetadata,
    GRPagedForwardMetadata,
    GRPagedKVState,
)
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.gr_paged_backend import (
    GRPagedAttentionBackend,
    validate_gr_paged_configuration,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")


def dense_attention(q, k, v, scale, offset=None):
    """Independent FP64 oracle, with explicit per-query/per-head legal keys."""
    result = torch.empty((*q.shape[:2], v.shape[-1]), dtype=q.dtype)
    groups = q.shape[1] // k.shape[1]
    for row in range(q.shape[0]):
        end = k.shape[0] if offset is None else offset + row + 1
        for head in range(q.shape[1]):
            key = k[:end, head // groups].double()
            value = v[:end, head // groups].double()
            scores = torch.mv(key, q[row, head].double()) * scale
            result[row, head] = torch.softmax(scores, 0) @ value
    return result


def prefill_references(q, k, v, scale, prefix):
    """Independent logical-KV FP64 reference and a precomputed BF16 error bound.

    Adapt FA2 v2.8.3.post2's forward-test criterion: at most twice the max
    error of a low-precision reference. Use FP64 instead of its FP32 high reference.
    This is distinct from the original atol=.002/rtol=.008 pointwise check.
    """
    groups = q.shape[1] // k.shape[1]
    key, value = (x.repeat_interleave(groups, dim=1) for x in (k, v))
    key_positions = torch.arange(k.shape[0], device=q.device)
    reference = torch.empty_like(q, dtype=torch.float64)
    key64 = key.double().permute(1, 2, 0)
    value64 = value.double().permute(1, 0, 2)
    for begin in range(0, q.shape[0], 64):
        end = min(begin + 64, q.shape[0])
        scores = q[begin:end].double().permute(1, 0, 2) @ key64 * scale
        positions = prefix + torch.arange(begin, end, device=q.device)
        scores.masked_fill_(key_positions[None, :] > positions[:, None], -torch.inf)
        reference[begin:end] = (scores.softmax(-1) @ value64).permute(1, 0, 2)

    # Scale K first and retain BF16 QK, softmax output and PV intermediates,
    # matching FA2's independent low-precision reference order.
    scores = torch.einsum("thd,shd->hts", q, key * scale)
    positions = prefix + torch.arange(q.shape[0], device=q.device)
    scores.masked_fill_(key_positions[None, :] > positions[:, None], -torch.inf)
    low = torch.einsum("hts,shd->thd", scores.softmax(-1).to(v.dtype), value)
    bound = 2 * (low.double() - reference.to(q.dtype).double()).abs().max().item()
    return reference, bound


def layout(context_k, context_v, beam_k, beam_v, page_size, ancestry):
    """Scatter known logical KV onto nonadjacent pages; poison padding."""
    context_len, kv_heads, dim = context_k.shape
    device = context_k.device
    steps, width = beam_k.shape[:2]
    context_page_count = (context_len + page_size - 1) // page_size
    step_page_count = (width + page_size - 1) // page_size
    page_ids = torch.arange(
        1, 2 * (context_page_count + steps * step_page_count), 2, device=device
    )
    context_pages = page_ids[:context_page_count]
    beam_pages = page_ids[context_page_count:].reshape(steps, step_page_count)
    pool_shape = (int(page_ids[-1] + 1) * page_size, kv_heads, dim)
    key_pool = torch.full(pool_shape, torch.nan, dtype=context_k.dtype, device=device)
    value_pool = torch.full_like(key_pool, torch.nan)
    positions = torch.arange(context_len, device=device)
    context_locs = (
        context_pages[positions // page_size] * page_size + positions % page_size
    )
    key_pool[context_locs] = context_k
    value_pool[context_locs] = context_v
    columns = torch.arange(width, device=device)
    for step in range(steps):
        slots = beam_pages[step, columns // page_size] * page_size + columns % page_size
        key_pool[slots] = beam_k[step]
        value_pool[slots] = beam_v[step]
    metadata = GRPagedForwardMetadata(
        page_size=page_size,
        context_len=context_len,
        beam_width=width,
        step=steps - 1,
        context_locs=context_locs,
        context_pages=context_pages,
        beam_pages=beam_pages,
        topk_indices=ancestry,
        out_cache_loc=slots,
    )
    return key_pool, value_pool, metadata


def cute_decode_attention(q, key_pool, value_pool, metadata, scale):
    """Adapt the existing single-group cases to the batched CUDA interface."""
    device = q.device
    return gr_paged_decode_attention(
        q=q.unsqueeze(0),
        key_pool=key_pool,
        value_pool=value_pool,
        context_pages=metadata.context_pages.to(device).unsqueeze(0),
        beam_pages=metadata.beam_pages.to(device).unsqueeze(0),
        ancestor_columns=metadata.topk_indices.to(device).unsqueeze(0),
        context_lens=torch.tensor(
            [metadata.context_len], dtype=torch.int32, device=device
        ),
        history_lens=torch.tensor(
            [metadata.step + 1], dtype=torch.int32, device=device
        ),
        page_size=metadata.page_size,
        scale=scale,
    ).squeeze(0)


def batched_decode_case(batch=8, *, dim=2, page_size=16, device="cpu"):
    width, heads, kv_heads = 5, 2, 1
    queries, expected, keys, values, groups = [], [], [], [], []
    page_offset = 0
    for b, context_len in enumerate((1, 17, 35, 129, 257, 513, 769, 913)[:batch]):
        steps = b % 3 + 1
        context_k = torch.randn(context_len, kv_heads, dim).bfloat16()
        context_v = torch.randn_like(context_k)
        beam_k = torch.randn(steps, width, kv_heads, dim).bfloat16()
        beam_v = torch.randn_like(beam_k)
        ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
        ancestry[:, 0] = torch.arange(width) // 2 if steps > 1 else torch.arange(width)
        q = torch.randn(width, heads, dim).bfloat16()
        output = torch.empty_like(q)
        for beam in range(width):
            k = torch.cat((context_k, beam_k[torch.arange(steps), ancestry[beam]]))
            v = torch.cat((context_v, beam_v[torch.arange(steps), ancestry[beam]]))
            output[beam : beam + 1] = dense_attention(
                q[beam : beam + 1], k, v, dim**-0.5
            )
        key, value, meta = layout(
            context_k, context_v, beam_k, beam_v, page_size, ancestry
        )
        slot_offset = page_offset * page_size
        groups.append(
            replace(
                meta,
                context_locs=(meta.context_locs + slot_offset).to(device),
                context_pages=(meta.context_pages + page_offset).to(device),
                beam_pages=(meta.beam_pages + page_offset).to(device),
                topk_indices=meta.topk_indices.to(device),
                out_cache_loc=(meta.out_cache_loc + slot_offset).to(device),
                persist_current=steps < 3,
            )
        )
        page_offset += key.shape[0] // page_size
        queries.append(q)
        expected.append(output)
        keys.append(key)
        values.append(value)
    # Scheduler rows hold all leaders, then each group's remaining beams.
    q = torch.cat([x[:1] for x in queries] + [x[1:] for x in queries])
    output = torch.cat([x[:1] for x in expected] + [x[1:] for x in expected])
    return (
        q.to(device),
        output,
        torch.cat(keys).to(device),
        torch.cat(values).to(device),
        GRPagedBatchMetadata.from_groups(groups),
    )


def graph_backend(device="cpu", max_context_len=64, *, max_rows=8, page_size=16):
    backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
    backend.page_size = page_size
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros(8, max_context_len, dtype=torch.int64, device=device),
        max_context_len=max_context_len,
    )
    backend.init_cuda_graph_state(max_rows, max_rows)
    return backend


class TestGRPagedAttention(unittest.TestCase):
    def test_batched_backend_preserves_scheduler_row_order(self):
        q, _, key, value, meta = batched_decode_case()
        backend = graph_backend(max_context_len=1024, max_rows=len(q))
        backend.forward_metadata = meta
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value))
        )
        bias = torch.arange(8, dtype=q.dtype)[:, None, None, None]
        backend._decode_attention = Mock(
            side_effect=lambda query, *args, **kwargs: query + bias
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            head_dim=2,
            scaling=1.0,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        actual = backend.forward_decode(
            q, None, None, layer, SimpleNamespace(), save_kv_cache=False
        )
        row_bias = torch.cat((torch.arange(8), torch.arange(8).repeat_interleave(4)))
        expected = q.reshape(len(q), -1) + row_bias[:, None].to(q.dtype)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        query = backend._decode_attention.call_args.args[0]
        self.assertEqual(query.shape, (8, 5, 2, 2))
        torch.testing.assert_close(query[:, 0], q[:8], atol=0, rtol=0)

    def test_prefill_consumes_previously_written_kv(self):
        context_k = torch.zeros(3, 1, 2)
        context_v = torch.tensor([2.0, 4.0, 6.0])[:, None, None].expand_as(context_k)
        beam_k = torch.zeros(1, 2, 1, 2)
        beam_v = torch.tensor([8.0, 10.0])[None, :, None, None].expand_as(beam_k)
        key, value, meta = layout(
            context_k, context_v, beam_k, beam_v, 16, torch.tensor([[0], [1]])
        )
        backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
        backend.page_size = 16
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value)), set_kv_buffer=Mock()
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=4,
            head_dim=2,
            scaling=1.0,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        backend.forward_metadata = SimpleNamespace(
            context_pages=meta.context_pages, context_len=3, prefix_len=0
        )
        # Keep this CPU test focused on the fused writer's KV ownership.
        expected = torch.tensor([2.0, 3.0, 4.0])[:, None].expand(3, 8)
        backend._prefill_attention = Mock(return_value=expected.reshape(3, 4, 2))
        q = torch.zeros_like(expected)
        # Absent or stale input K/V must not replace a fused writer's data.
        for kv in (None, torch.full((len(expected), 1, 2), torch.nan)):
            with self.subTest(missing_kv=kv is None):
                actual = backend.forward_extend(
                    q, kv, kv, layer, SimpleNamespace(), save_kv_cache=False
                )
                torch.testing.assert_close(actual, expected)
                query, key_arg, value_arg, metadata_arg, scale = (
                    backend._prefill_attention.call_args.args
                )
                self.assertEqual(query.shape, (3, 4, 2))
                self.assertIs(key_arg, key)
                self.assertIs(value_arg, value)
                self.assertIs(metadata_arg, backend.forward_metadata)
                self.assertEqual(scale, layer.scaling)
        backend.token_to_kv_pool.set_kv_buffer.assert_not_called()

    def test_configuration_scope(self):
        base = dict(
            enable_gr=True,
            attention_backend="gr_paged",
            page_size=16,
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            cuda_graph_backend_decode="disabled",
            cuda_graph_backend_prefill="disabled",
        )
        for tp in (1, 2, 4):
            for disable_overlap in (False, True):
                for prefill_graph in ("disabled", "breakable"):
                    for decode_graph in ("disabled", "full"):
                        validate_gr_paged_configuration(
                            {
                                **base,
                                "tp_size": tp,
                                "disable_overlap_schedule": disable_overlap,
                                "cuda_graph_backend_prefill": prefill_graph,
                                "cuda_graph_backend_decode": decode_graph,
                            }
                        )
        for key, value in dict(
            enable_gr=False,
            page_size=0,
            tp_size=8,
            pp_size=2,
            dcp_size=2,
            attn_cp_size=2,
            enable_hierarchical_cache=True,
            enable_lora=True,
            chunked_prefill_size=256,
            decode_attention_backend="flashinfer",
            cuda_graph_backend_decode="breakable",
            cuda_graph_backend_prefill="full",
            quantization="fp8",
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_gr_paged_configuration({**base, key: value})


class TestGRPagedGraphMetadata(unittest.TestCase):
    def test_batched_native_provider_keeps_fixed_addresses_and_refreshes_rows(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        q, _, _, _, meta = batched_decode_case()
        backend = graph_backend(max_context_len=1024, max_rows=len(q))
        provider = GRPagedBeamGraphInputs(backend, 5, 3, max_groups=8)
        captured = provider.prepare_capture_inputs(len(q))
        buffers = (*captured.decode_views, captured.context_lens, captured.history_lens)
        pointers = [x.data_ptr() for x in (*buffers, captured.row_indices)]
        self.assertEqual(captured.batch_size, 8)
        self.assertEqual(captured.row_indices.shape, (8, 5))
        self.assertFalse(provider.can_replay(meta, graph_size=len(q) + 5))
        reversed_meta = GRPagedBatchMetadata.from_groups(reversed(meta.groups))
        reversed_meta.row_indices.copy_(meta.row_indices.roll(1, dims=0))
        for source in (meta, reversed_meta):
            with patch(
                "sglang.srt.beam_search.gr_graph_inputs._load_gr_graph_inputs"
            ) as pack:
                self.assertIs(provider.load_replay_inputs(source), captured)
            calls = pack.__getitem__.return_value.call_args_list
            self.assertEqual(len(calls), 8)
            self.assertEqual(
                [call.args[4:6] for call in calls],
                [(group.context_len, group.step + 1) for group in source.groups],
            )
            self.assertEqual(
                [call.args[6] for call in calls],
                [int(group.persist_current) for group in source.groups],
            )
            self.assertEqual(len({call.args[3].data_ptr() for call in calls}), 8)
            current = (
                *captured.decode_views,
                captured.context_lens,
                captured.history_lens,
            )
            self.assertEqual(
                [x.data_ptr() for x in (*current, captured.row_indices)], pointers
            )
            torch.testing.assert_close(captured.row_indices, source.row_indices)
            self.assertIs(backend._loaded_beam_graph_inputs[0], source)
        single = provider.prepare_capture_inputs(5)
        self.assertEqual(single.batch_size, 1)
        self.assertIsNone(single.row_indices)
        self.assertIs(provider.prepare_capture_inputs(40), captured)

    def test_fixed_width_generic_graph_loads_ragged_groups(self):
        q, _, _, _, meta = batched_decode_case()
        with patch(
            "sglang.srt.layers.attention.gr_paged_backend."
            "envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get",
            return_value=5,
        ):
            backend = graph_backend(max_context_len=1024, max_rows=len(q))
        captured = backend.prepare_beam_graph_inputs(len(q), 3)
        buffers = (*captured.decode_views, captured.context_lens, captured.history_lens)
        pointers = [x.data_ptr() for x in (*buffers, captured.row_indices)]
        for source in (meta, GRPagedBatchMetadata.from_groups(reversed(meta.groups))):
            self.assertIs(backend.load_beam_graph_inputs(source, len(q), 3), captured)
            self.assertEqual(
                captured.context_lens.tolist(), [x.context_len for x in source.groups]
            )
            self.assertEqual(
                captured.history_lens.tolist(), [x.step + 1 for x in source.groups]
            )
            self.assertEqual(
                captured.persist_current.tolist(),
                [int(x.persist_current) for x in source.groups],
            )
            self.assertEqual(captured.beam_widths.tolist(), [5] * len(source.groups))
            pages, beam_pages, ancestors = captured.decode_views
            for b, group in enumerate(source.groups):
                steps = group.step + 1
                torch.testing.assert_close(
                    pages[b, : group.context_pages.numel()], group.context_pages
                )
                torch.testing.assert_close(
                    beam_pages[b, :steps], group.beam_pages[:steps]
                )
                torch.testing.assert_close(ancestors[b, :, :steps], group.topk_indices)
            torch.testing.assert_close(captured.row_indices, source.row_indices)
            current = (
                *captured.decode_views,
                captured.context_lens,
                captured.history_lens,
            )
            self.assertEqual(
                [x.data_ptr() for x in (*current, captured.row_indices)], pointers
            )

    def test_provider_snapshot_survives_parent_padded_replay_view(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        captured = provider.prepare_capture_inputs(4)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, meta = layout(context, context, beam, beam, 16, ancestry)
        # This CPU regression checks the provider/backend handoff, not GPU packing.
        with patch(
            "sglang.srt.beam_search.gr_graph_inputs._load_gr_graph_inputs"
        ) as pack:
            self.assertIs(provider.load_replay_inputs(meta), captured)
        pack.__getitem__.return_value.assert_called_once()
        self.assertIs(backend._loaded_beam_graph_inputs[0], meta)
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        backend.load_beam_graph_inputs = Mock(
            side_effect=AssertionError("provider inputs must not be copied twice")
        )
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("provider inputs must not be reset")
        )
        # The unmodified parent runner creates a padded view without .beam.
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            beam=None,
            gr_paged_metadata=meta,
        )
        for _ in range(2):
            backend.forward_metadata = None
            backend.context_lens = torch.tensor([-1])
            backend.history_lens = torch.tensor([-1])
            backend.init_forward_metadata_out_graph(batch)
            self.assertIs(backend.forward_metadata, captured)
            self.assertIs(backend.context_lens, captured.context_lens)
            self.assertIs(backend.history_lens, captured.history_lens)
            self.assertIs(batch.gr_paged_metadata, meta)
            self.assertEqual(
                [tensor.data_ptr() for tensor in captured.decode_views], pointers
            )
        backend.load_beam_graph_inputs.assert_not_called()
        backend.prepare_beam_graph_inputs.assert_not_called()

    def test_new_source_cannot_reuse_provider_snapshot(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        legacy = backend.prepare_beam_graph_inputs(4, 3)
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, source = layout(context, context, beam, beam, 16, ancestry)
        backend.bind_beam_graph_inputs(provider.snapshot, source=source)
        backend.load_beam_graph_inputs = Mock(wraps=backend.load_beam_graph_inputs)
        # Equal-valued metadata is still a new replay source, as is a new request.
        equal_source = replace(source)
        context = torch.zeros(33, 1, 2)
        beam = torch.zeros(1, 4, 1, 2)
        _, _, new_request = layout(context, context, beam, beam, 16, ancestry[:, :1])
        for meta in (equal_source, new_request, source):
            with self.subTest(context=meta.context_len, history=meta.step + 1):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=4,
                    beam=None,
                    gr_paged_metadata=meta,
                )
                backend.init_forward_metadata_out_graph(batch)
                self.assertIs(backend.forward_metadata, legacy)
                self.assertIsNot(backend.forward_metadata, provider.snapshot)
                self.assertIsNone(backend._loaded_beam_graph_inputs)
                self.assertEqual(backend.context_lens.tolist(), [meta.context_len])
                self.assertEqual(backend.history_lens.tolist(), [meta.step + 1])
                backend.load_beam_graph_inputs.assert_called_with(meta, 4)
        self.assertEqual(backend.load_beam_graph_inputs.call_count, 3)

    def test_capture_binds_nested_provider_snapshot_before_warmup(self):
        from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        captured = provider.prepare_capture_inputs(4)
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("capture must use the provider snapshot")
        )
        backend.load_beam_graph_inputs = Mock(
            side_effect=AssertionError("capture has no runtime metadata to load")
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            beam=BeamForwardInputs(gr_paged_metadata=captured),
            gr_paged_metadata=None,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertIs(backend.forward_metadata, captured)
        self.assertIs(backend.context_lens, captured.context_lens)
        self.assertIs(backend.history_lens, captured.history_lens)
        self.assertEqual(backend.context_lens.tolist(), [1])
        self.assertEqual(backend.history_lens.tolist(), [0])
        backend.prepare_beam_graph_inputs.assert_not_called()
        backend.load_beam_graph_inputs.assert_not_called()

    def test_only_native_beam_runner_attaches_gr_beam_inputs(self):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
        )
        from sglang.srt.beam_search.forward_inputs import build_beam_forward_inputs

        meta = object()
        batch = SimpleNamespace(gr_paged_metadata=meta)
        runner = SimpleNamespace(decode_cuda_graph_runner=None)
        with (
            patch(
                "sglang.srt.beam_search.forward_inputs.build_trie_row_levels",
                return_value=None,
            ),
            patch(
                "sglang.srt.beam_search.forward_inputs.shared_context_attention.build_metadata",
                return_value=None,
            ),
        ):
            self.assertIsNone(build_beam_forward_inputs(batch, runner))
            runner.decode_cuda_graph_runner = BeamDecodeCudaGraphRunner.__new__(
                BeamDecodeCudaGraphRunner
            )
            inputs = build_beam_forward_inputs(batch, runner)
        self.assertIs(inputs.gr_paged_metadata, meta)
        self.assertIsNone(inputs.trie_levels)
        self.assertIsNone(inputs.attention_metadata)
        self.assertIs(batch.gr_paged_metadata, meta)

    def test_beam_graph_binds_loaded_inputs_without_loading_or_resetting_again(self):
        backend = graph_backend()
        captured = backend.prepare_beam_graph_inputs(4, 3)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, meta = layout(context, context, beam, beam, 16, ancestry)
        backend.load_beam_graph_inputs = Mock(wraps=backend.load_beam_graph_inputs)
        self.assertIs(backend.load_beam_graph_inputs(meta, 4, 3), captured)
        expected = [tensor.clone() for tensor in captured.decode_views]
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        # The runner attaches the already loaded snapshot to its capture/replay view.
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, batch_size=4, gr_paged_metadata=captured
        )
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("loaded graph inputs must not be reset")
        )
        for in_capture in (True, False):
            backend.context_lens = torch.tensor([-1])
            backend.history_lens = torch.tensor([-1])
            backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)
            self.assertIs(backend.forward_metadata, captured)
            self.assertIs(backend.context_lens, captured.context_lens)
            self.assertIs(backend.history_lens, captured.history_lens)
            self.assertEqual(backend.context_lens.tolist(), [17])
            self.assertEqual(backend.history_lens.tolist(), [2])
            self.assertEqual(
                [tensor.data_ptr() for tensor in captured.decode_views], pointers
            )
            for actual, before in zip(captured.decode_views, expected):
                torch.testing.assert_close(actual, before)
        backend.load_beam_graph_inputs.assert_called_once_with(meta, 4, 3)

    def test_beam_graph_rejects_wrong_width_or_history_beyond_capacity(self):
        backend = graph_backend()
        backend.prepare_beam_graph_inputs(4, 2)
        for width, steps in ((4, 3), (2, 2)):
            with self.subTest(width=width, history=steps):
                context = torch.zeros(17, 1, 2)
                beam = torch.zeros(steps, width, 1, 2)
                ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
                _, _, meta = layout(context, context, beam, beam, 16, ancestry)
                with self.assertRaisesRegex(ValueError, "decode graph capacity"):
                    backend.load_beam_graph_inputs(meta, 4, 2)

    def test_replay_refreshes_pages_ancestry_and_lengths_at_fixed_addresses(self):
        backend = graph_backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, batch_size=8, gr_paged_metadata=None
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        captured = backend.forward_metadata
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        length_pointers = (
            backend.context_lens.data_ptr(),
            backend.history_lens.data_ptr(),
        )
        self.assertEqual((captured.beam_width, captured.page_size), (8, 16))

        # Long -> short -> long covers stale pages and ancestry from prior requests.
        for context_len, width, steps in ((35, 5, 3), (1, 2, 1), (49, 3, 2)):
            with self.subTest(context=context_len, width=width, history=steps):
                context = torch.zeros(context_len, 1, 2)
                beam = torch.zeros(steps, width, 1, 2)
                ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
                ancestry[:, 0] = 0
                _, _, meta = layout(context, context, beam, beam, 16, ancestry)
                batch.gr_paged_metadata = meta
                backend.init_forward_metadata_out_graph(batch)
                self.assertIs(backend.forward_metadata, captured)
                self.assertEqual(
                    [tensor.data_ptr() for tensor in captured.decode_views], pointers
                )
                self.assertEqual(
                    (backend.context_lens.data_ptr(), backend.history_lens.data_ptr()),
                    length_pointers,
                )
                self.assertEqual(backend.context_lens.tolist(), [context_len])
                self.assertEqual(backend.history_lens.tolist(), [steps])
                context_pages, beam_pages, ancestors = captured.decode_views
                torch.testing.assert_close(
                    context_pages[0, : meta.context_pages.numel()],
                    meta.context_pages,
                    check_dtype=False,
                )
                torch.testing.assert_close(
                    beam_pages[0, :steps, : meta.beam_pages.shape[1]],
                    meta.beam_pages[:steps],
                    check_dtype=False,
                )
                torch.testing.assert_close(
                    ancestors[0, :width, :steps], ancestry, check_dtype=False
                )
                self.assertEqual(torch.count_nonzero(ancestors[0, width:, :steps]), 0)

    def test_missing_runtime_metadata_is_not_treated_as_a_dummy(self):
        backend = graph_backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, batch_size=8, gr_paged_metadata=None
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        with self.assertRaises(ValueError):
            backend.init_forward_metadata_out_graph(batch)

    def test_dummy_warmup_initializes_metadata_before_graph_state_exists(self):
        backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
        backend.page_size = 16
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros(8, 64, dtype=torch.int64), max_context_len=64
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, batch_size=4, gr_paged_metadata=None
        )
        backend.init_dummy_forward_metadata(batch)
        self.assertEqual(backend.forward_metadata.beam_width, 4)
        self.assertGreater(backend.context_lens.item(), 0)
        self.assertEqual(backend.history_lens.item(), 0)

    def test_decode_metadata_read_end_uses_explicit_selection_fence(self):
        backend = graph_backend()
        self.assertTrue(backend.requires_eager_metadata)
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)
        self.assertIs(
            backend.shared_read_ends(ForwardMode.DECODE), SharedReadEnds.IN_REPLAY
        )
        self.assertEqual(
            backend.shared_read_ends(ForwardMode.EXTEND), SharedReadEnds.UNKNOWN
        )


@unittest.skipUnless(torch.cuda.is_available(), "FA4 prefill requires CUDA")
class TestFA4GRPagedPrefillAttention(unittest.TestCase):
    def setUp(self):
        if not is_flash_attention_v4_available():
            self.skipTest("SGLang FA4 CuTe kernels are unavailable")
        if torch.cuda.get_device_capability()[0] not in (9, 10, 11, 12):
            self.skipTest("FA4 paged prefill requires Hopper or Blackwell")
        torch.manual_seed(17)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", tf32)
        torch.backends.cuda.matmul.allow_tf32 = False

    def _backend(self, q, key, value, metadata, prefix):
        backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
        backend.page_size = metadata.page_size
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=metadata.context_locs[None]
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value)), set_kv_buffer=Mock()
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[len(q)],
            extend_prefix_lens_cpu=[prefix],
            req_pool_indices=torch.tensor([0], device=q.device),
        )
        backend.init_forward_metadata(batch)
        meta = backend.forward_metadata
        self.assertEqual(meta.prefill_page_size, gcd(metadata.page_size, 64))
        self.assertEqual(meta.cache_seqlens.tolist(), [metadata.context_len])
        self.assertEqual(meta.cu_seqlens_q.tolist(), [0, len(q)])
        torch.testing.assert_close(meta.context_pages, metadata.context_pages)
        positions = torch.arange(metadata.context_len, device=q.device)
        slots = (
            meta.block_table[0, positions // meta.prefill_page_size].long()
            * meta.prefill_page_size
            + positions % meta.prefill_page_size
        )
        torch.testing.assert_close(slots, metadata.context_locs, atol=0, rtol=0)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=q.shape[1],
            head_dim=q.shape[2],
            scaling=q.shape[2] ** -0.5,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        return backend, layer, batch

    def _check_precision(self, actual, reference, bound):
        self.assertEqual(actual.shape, reference.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(actual).all().item())
        rounded = reference.to(actual.dtype).double()
        error = (actual.double() - rounded).abs()
        strict_count = (error > 0.002 + 0.008 * rounded.abs()).sum().item()
        if strict_count:
            print(
                f"FA4 prefill {tuple(actual.shape)}: original pointwise tolerance "
                f"failed at {strict_count}/{actual.numel()} elements; "
                f"max error={error.max().item():.8g}, BF16 reference bound={bound:.8g}"
            )
        self.assertLessEqual(error.max().item(), bound)

    @torch.inference_mode()
    def test_batched_prefill_preserves_request_boundaries_and_prefixes(self):
        context_lens = (1, 17, 35, 64, 65, 97, 128, 129)
        prefixes = (0, 3, 34, 17, 64, 0, 96, 128)
        request_rows = (7, 1, 6, 0, 5, 2, 4, 3)
        page_size, dim = 128, 128
        req_to_token = torch.zeros(8, max(context_lens), dtype=torch.int64)
        queries, references, keys, values, cu_seqlens = [], [], [], [], [0]
        page_offset = 0
        for b, (length, prefix) in enumerate(zip(context_lens, prefixes)):
            q = torch.randn(length - prefix, 2, dim).bfloat16()
            k = torch.randn(length, 1, dim).bfloat16()
            v = torch.randn_like(k) + b
            references.append(dense_attention(q, k, v, dim**-0.5, offset=prefix))
            unused = torch.full((1, 1, 1, dim), torch.nan, dtype=k.dtype)
            key, value, meta = layout(
                k, v, unused, unused, page_size, torch.zeros(1, 1, dtype=torch.int64)
            )
            req_to_token[request_rows[b], :length] = (
                meta.context_locs + page_offset * page_size
            )
            page_offset += len(key) // page_size
            queries.append(q)
            keys.append(key)
            values.append(value)
            cu_seqlens.append(cu_seqlens[-1] + len(q))
        key, value = torch.cat(keys).cuda(), torch.cat(values).cuda()
        query = torch.cat(queries).cuda()
        backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
        backend.page_size = page_size
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token.cuda())
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value)), set_kv_buffer=Mock()
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[c - p for c, p in zip(context_lens, prefixes)],
            extend_prefix_lens_cpu=list(prefixes),
            req_pool_indices=torch.tensor(request_rows, device="cuda"),
        )
        backend.init_forward_metadata(batch)
        self.assertEqual(
            backend.forward_metadata.cache_seqlens.tolist(), list(context_lens)
        )
        self.assertEqual(backend.forward_metadata.cu_seqlens_q.tolist(), cu_seqlens)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            head_dim=dim,
            scaling=dim**-0.5,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        actual = backend.forward_extend(
            query.flatten(1), None, None, layer, batch, save_kv_cache=False
        )
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(
            actual.cpu(), torch.cat(references).flatten(1), atol=0.002, rtol=0.008
        )
        backend.token_to_kv_pool.set_kv_buffer.assert_not_called()

    @torch.inference_mode()
    def test_pages_prefix_gqa_and_strided_pool(self):
        for dim in (64, 128):
            for page_size in (1, 2, 4, 8, 16, 32, 64, 96, 128, 256):
                for prefix in (0, 17):
                    with self.subTest(dim=dim, page_size=page_size, prefix=prefix):
                        length = page_size + 17
                        q = torch.randn(
                            length - prefix, 4, dim, device="cuda"
                        ).bfloat16()
                        k = torch.randn(length, 2, dim, device="cuda").bfloat16()
                        v = torch.randn_like(k)
                        reference, bound = prefill_references(
                            q, k, v, dim**-0.5, prefix
                        )
                        # Reuse the PR's fragmented layout; unused KV stays NaN.
                        unused = torch.full_like(k[:1, None], torch.nan)
                        key, value, metadata = layout(
                            k,
                            v,
                            unused,
                            unused,
                            page_size,
                            torch.zeros(1, 1, dtype=torch.int64, device=q.device),
                        )
                        if prefix:
                            pools = []
                            for pool in (key, value):
                                backing = pool.new_full(
                                    (len(pool), 2, 2, dim), torch.nan
                                )
                                backing[:, 0].copy_(pool)
                                pools.append(backing[:, 0])
                            key, value = pools
                            self.assertFalse(key.is_contiguous())
                        backend, layer, batch = self._backend(
                            q, key, value, metadata, prefix
                        )
                        actual = backend.forward_extend(
                            q.flatten(1), None, None, layer, batch, save_kv_cache=False
                        ).reshape_as(q)
                        self._check_precision(actual, reference, bound)
                        dense = flash_attn_with_kvcache(
                            q=q,
                            k_cache=k[None],
                            v_cache=v[None],
                            cache_seqlens=backend.forward_metadata.cache_seqlens,
                            cu_seqlens_q=backend.forward_metadata.cu_seqlens_q,
                            max_seqlen_q=len(q),
                            softmax_scale=layer.scaling,
                            causal=True,
                            num_splits=0,
                        )
                        torch.testing.assert_close(
                            actual, dense, atol=0.002, rtol=0.008
                        )
                        if page_size == 16:
                            # Breakable Graph supplies a stable output slice;
                            # FA4 must write it directly and leave padding alone.
                            storage = q.new_full(
                                (len(q) + 2, q.shape[1] * dim), torch.nan
                            )
                            batch._attn_output = storage[: len(q)]
                            direct = backend.forward_extend(
                                q.flatten(1),
                                None,
                                None,
                                layer,
                                batch,
                                save_kv_cache=False,
                            )
                            self.assertEqual(
                                direct.data_ptr(), batch._attn_output.data_ptr()
                            )
                            torch.testing.assert_close(
                                direct.reshape_as(q), actual, atol=0, rtol=0
                            )
                            self.assertTrue(torch.isnan(storage[len(q) :]).all().item())
                        backend.token_to_kv_pool.set_kv_buffer.assert_not_called()

    @torch.inference_mode()
    def test_offset_causality_and_previously_written_kv(self):
        for dim in (64, 128):
            for page_size in (16, 128, 256):
                with self.subTest(dim=dim, page_size=page_size):
                    k = torch.zeros(5, 1, dim, device="cuda", dtype=torch.bfloat16)
                    v = torch.tensor([1, 2, 3, 4, 1000], device=k.device, dtype=k.dtype)
                    v = v[:, None, None].expand_as(k)
                    unused = torch.full_like(k[:1, None], torch.nan)
                    key, value, metadata = layout(
                        k,
                        v,
                        unused,
                        unused,
                        page_size,
                        torch.zeros(1, 1, dtype=torch.int64, device=k.device),
                    )
                    q = k.new_zeros(2, 8 * dim)[:, : 4 * dim]
                    backend, layer, batch = self._backend(
                        q.reshape(2, 4, dim), key, value, metadata, 3
                    )
                    expected = q.new_tensor([2.5, 202])[:, None].expand_as(q)
                    for kv in (None, torch.full_like(k[3:], torch.nan)):
                        with self.subTest(missing_kv=kv is None):
                            actual = backend.forward_extend(
                                q, kv, kv, layer, batch, save_kv_cache=False
                            )
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    backend.token_to_kv_pool.set_kv_buffer.assert_not_called()

    @torch.inference_mode()
    def test_recsys_default_shape_precision(self):
        # Preserve the full shape/RNG of the two observed near-zero deviations.
        # Improved kernels may eliminate them: do not require a failure count
        # or hard-code historical kernel outputs.
        torch.manual_seed(42)
        q = torch.randn(4700, 16, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4700, 8, 128, device=q.device, dtype=q.dtype)
        v = torch.randn_like(k)
        reference, bound = prefill_references(q, k, v, 128**-0.5, 0)
        unused = torch.full_like(k[:1, None], torch.nan)
        key, value, metadata = layout(
            k,
            v,
            unused,
            unused,
            16,
            torch.zeros(1, 1, dtype=torch.int64, device=q.device),
        )
        backend, layer, batch = self._backend(q, key, value, metadata, 0)
        actual = backend.forward_extend(
            q.flatten(1), None, None, layer, batch, save_kv_cache=False
        ).reshape_as(q)
        self._check_precision(actual, reference, bound)
        dense = flash_attn_with_kvcache(
            q=q,
            k_cache=k[None],
            v_cache=v[None],
            cache_seqlens=backend.forward_metadata.cache_seqlens,
            cu_seqlens_q=backend.forward_metadata.cu_seqlens_q,
            max_seqlen_q=len(q),
            softmax_scale=layer.scaling,
            causal=True,
            num_splits=0,
        )
        torch.testing.assert_close(actual, dense, atol=0.002, rtol=0.008)


@unittest.skipUnless(torch.cuda.is_available(), "CuTe decode requires CUDA")
class TestCuTeGRPagedAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    @torch.inference_mode()
    def test_current_kv_direct_read_separate_store_and_graph_runtime_persistence(self):
        batch, heads, kv_heads, dim, page_size = 2, 4, 2, 128, 128
        # The first case has multiple context splits; the second has one split
        # and an incomplete beam CTA. Its D stride also exercises scalar copy.
        # Both use fragmented physical pages.
        for width, context_lens, source_step in (
            (17, (513, 769), 1),
            (129, (145, 179), 2),
        ):
            with self.subTest(width=width):
                rows = torch.cat(
                    (
                        torch.arange(batch)[:, None],
                        torch.arange(batch, batch * width).reshape(batch, width - 1),
                    ),
                    dim=1,
                )
                q = torch.randn(batch, width, heads, dim).bfloat16()
                expected = torch.empty_like(q)
                source_storage = torch.randn(
                    batch * width, (heads + 2 * kv_heads) * dim * source_step
                ).bfloat16()
                source = source_storage[:, ::source_step]
                current_k = source[:, heads * dim : (heads + kv_heads) * dim].view(
                    -1, kv_heads, dim
                )
                current_v = source[:, (heads + kv_heads) * dim :].view(
                    -1, kv_heads, dim
                )
                keys, values, groups, current_slots = [], [], [], []
                page_offset = 0
                for b, (length, steps) in enumerate(zip(context_lens, (1, 3))):
                    context_k = torch.randn(length, kv_heads, dim).bfloat16()
                    context_v = torch.randn_like(context_k)
                    beam_k = torch.randn(steps, width, kv_heads, dim).bfloat16()
                    beam_v = torch.randn_like(beam_k)
                    ancestry = (
                        torch.arange(width)[:, None].expand(width, steps).clone()
                    )
                    ancestry[:, :-1] //= 2
                    current_k[rows[b]] = beam_k[-1]
                    current_v[rows[b]] = beam_v[-1]
                    for beam in range(width):
                        indices = torch.arange(steps), ancestry[beam]
                        expected[b, beam : beam + 1] = dense_attention(
                            q[b, beam : beam + 1],
                            torch.cat((context_k, beam_k[indices])),
                            torch.cat((context_v, beam_v[indices])),
                            dim**-0.5,
                        )
                    key, value, meta = layout(
                        context_k, context_v, beam_k, beam_v, page_size, ancestry
                    )
                    groups.append(
                        replace(
                            meta,
                            context_pages=meta.context_pages + page_offset,
                            beam_pages=meta.beam_pages + page_offset,
                        )
                    )
                    current_slots.append(
                        meta.out_cache_loc + page_offset * page_size
                    )
                    page_offset += key.shape[0] // page_size
                    keys.append(key)
                    values.append(value)

                key, value = torch.cat(keys).cuda(), torch.cat(values).cuda()
                metadata = GRPagedBatchMetadata.from_groups(groups)
                pages, beam_pages, ancestors = (
                    x.cuda() for x in metadata.decode_views
                )
                inputs = dict(
                    q=q.cuda(),
                    key_pool=key,
                    value_pool=value,
                    context_pages=pages,
                    beam_pages=beam_pages,
                    ancestor_columns=ancestors,
                    context_lens=torch.tensor(
                        context_lens, dtype=torch.int32, device="cuda"
                    ),
                    history_lens=torch.tensor([1, 3], dtype=torch.int32, device="cuda"),
                    page_size=page_size,
                    scale=dim**-0.5,
                    _workspace={},
                )
                # Also exercise sharing a workspace with the pool-read interface.
                legacy = gr_paged_decode_attention(**inputs)
                torch.testing.assert_close(
                    legacy.cpu(), expected, atol=0.002, rtol=0.008
                )
                source_storage = source_storage.cuda()
                source = source_storage[:, ::source_step]
                current_k = source[:, heads * dim : (heads + kv_heads) * dim].view(
                    -1, kv_heads, dim
                )
                current_v = source[:, (heads + kv_heads) * dim :].view(
                    -1, kv_heads, dim
                )
                self.assertFalse(current_k.is_contiguous())
                self.assertFalse(current_v.is_contiguous())
                self.assertEqual(current_k.stride(-1), source_step)
                self.assertEqual(current_v.stride(-1), source_step)
                current_slots = torch.stack(current_slots).cuda()
                key[current_slots.flatten()] = torch.nan
                value[current_slots.flatten()] = torch.nan
                before_k, before_v = key.clone(), value.clone()
                persist = torch.zeros(batch, dtype=torch.int32, device="cuda")
                valid_widths = torch.full_like(persist, width)
                rows = rows.cuda()
                inputs.update(
                    current_key=current_k,
                    current_value=current_v,
                    persist_current=persist,
                    row_indices=rows,
                    beam_widths=valid_widths,
                )
                for _ in range(3):
                    gr_paged_decode_attention(**inputs)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = gr_paged_decode_attention(**inputs)
                cases = (
                    ((0, 0), (width, width)),
                    ((1, 0), (width, width)),
                    ((0, 1), (width, width)),
                    ((1, 1), (width - 1, width - 2)),
                )
                for flags, widths in cases:
                    key.copy_(before_k)
                    value.copy_(before_v)
                    persist.copy_(
                        torch.tensor(flags, dtype=persist.dtype, device="cuda")
                    )
                    valid_widths.copy_(
                        torch.tensor(widths, dtype=valid_widths.dtype, device="cuda")
                    )
                    graph.replay()
                    actual = output.cpu()
                    for b, limit in enumerate(widths):
                        torch.testing.assert_close(
                            actual[b, :limit],
                            expected[b, :limit],
                            atol=0.002,
                            rtol=0.008,
                        )
                    want_k, want_v = before_k.clone(), before_v.clone()
                    for b, (keep, limit) in enumerate(zip(flags, widths)):
                        if keep:
                            want_k[current_slots[b, :limit]] = current_k[
                                rows[b, :limit]
                            ]
                            want_v[current_slots[b, :limit]] = current_v[
                                rows[b, :limit]
                            ]
                    # Compare every slot, including context, past, and padding.
                    torch.testing.assert_close(
                        key, want_k, atol=0, rtol=0, equal_nan=True
                    )
                    torch.testing.assert_close(
                        value, want_v, atol=0, rtol=0, equal_nan=True
                    )

    def test_split_one_output_with_transposed_head_and_dim(self):
        width, heads, kv_heads, steps = 17, 4, 2, 2
        for dim in (64, 128):
            context_k = torch.randn(35, kv_heads, dim).bfloat16()
            context_v = torch.randn_like(context_k)
            beam_k = torch.randn(steps, width, kv_heads, dim).bfloat16()
            beam_v = torch.randn_like(beam_k)
            ancestry = torch.stack((torch.arange(width) // 2, torch.arange(width)), 1)
            query = torch.randn(width, heads, dim).bfloat16()
            expected = torch.empty_like(query)
            for beam in range(width):
                k = torch.cat((context_k, beam_k[torch.arange(steps), ancestry[beam]]))
                v = torch.cat((context_v, beam_v[torch.arange(steps), ancestry[beam]]))
                expected[beam : beam + 1] = dense_attention(
                    query[beam : beam + 1], k, v, dim**-0.5
                )
            queries = (
                query.cuda(),
                query.transpose(1, 2).contiguous().cuda().transpose(1, 2),
            )
            self.assertNotEqual(queries[1].stride(-1), 1)
            for page_size in (1, 128):
                key, value, meta = layout(
                    context_k, context_v, beam_k, beam_v, page_size, ancestry
                )
                inputs = dict(
                    key_pool=key.cuda(),
                    value_pool=value.cuda(),
                    context_pages=meta.context_pages.cuda().unsqueeze(0),
                    beam_pages=meta.beam_pages.cuda().unsqueeze(0),
                    ancestor_columns=meta.topk_indices.cuda().unsqueeze(0),
                    context_lens=torch.tensor([35], dtype=torch.int32, device="cuda"),
                    history_lens=torch.tensor(
                        [steps], dtype=torch.int32, device="cuda"
                    ),
                    page_size=page_size,
                    scale=dim**-0.5,
                )
                for q in queries:
                    with self.subTest(dim=dim, page_size=page_size, stride=q.stride()):
                        actual = gr_paged_decode_attention(q.unsqueeze(0), **inputs)
                        self.assertEqual(actual.stride(-1), q.stride(-1))
                        torch.testing.assert_close(
                            actual.squeeze(0).cpu(), expected, atol=0.002, rtol=0.008
                        )
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            output = gr_paged_decode_attention(q.unsqueeze(0), **inputs)
                        graph.replay()
                        torch.testing.assert_close(
                            output.squeeze(0).cpu(), expected, atol=0.002, rtol=0.008
                        )

    def test_batched_backend_and_native_graph_match_independent_groups(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        for batch_size in (1, 8):
            with self.subTest(batch_size=batch_size):
                q, expected, key, value, meta = batched_decode_case(
                    batch_size, dim=128, page_size=128, device="cuda"
                )
                backend = graph_backend("cuda", 1024, max_rows=40, page_size=128)
                backend.token_to_kv_pool = SimpleNamespace(
                    get_kv_buffer=Mock(return_value=(key, value))
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE, gr_paged_metadata=meta
                )
                backend.init_forward_metadata(batch)
                layer = SimpleNamespace(
                    layer_id=0,
                    tp_q_head_num=2,
                    head_dim=128,
                    scaling=128**-0.5,
                    is_cross_attention=False,
                    logit_cap=0,
                    sliding_window_size=-1,
                )
                actual = backend.forward_decode(
                    q, None, None, layer, batch, save_kv_cache=False
                )
                torch.testing.assert_close(
                    actual.cpu(), expected.flatten(1), atol=0.002, rtol=0.008
                )
                provider = GRPagedBeamGraphInputs(backend, 5, 3, max_groups=8)
                captured = provider.prepare_capture_inputs(len(q))
                provider.load_replay_inputs(meta)
                query = q.clone()
                for _ in range(3):
                    backend.forward_decode(
                        query, None, None, layer, batch, save_kv_cache=False
                    )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = backend.forward_decode(
                        query, None, None, layer, batch, save_kv_cache=False
                    )
                graph.replay()
                torch.testing.assert_close(
                    output.cpu(), expected.flatten(1), atol=0.002, rtol=0.008
                )
                # Reorder complete groups: each has different pages and C/S.
                leaders = torch.arange(batch_size - 1, -1, -1)
                members = (
                    torch.arange(batch_size, len(q))
                    .reshape(batch_size, 4)
                    .flip(0)
                    .flatten()
                )
                order = torch.cat((leaders, members))
                reordered = GRPagedBatchMetadata.from_groups(reversed(meta.groups))
                pointers = [x.data_ptr() for x in captured.decode_views]
                self.assertIs(provider.load_replay_inputs(reordered), captured)
                query.copy_(q.index_select(0, order.to(q.device)))
                graph.replay()
                torch.testing.assert_close(
                    output.cpu(),
                    expected.index_select(0, order).flatten(1),
                    atol=0.002,
                    rtol=0.008,
                )
                self.assertEqual(
                    [x.data_ptr() for x in captured.decode_views], pointers
                )

    def test_decode_preparation_waits_for_ancestry_producer(self):
        schedule, forward = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(schedule):
            state = GRPagedKVState(17, 4, 4, 16)
            allocator = SimpleNamespace(
                page_size=16,
                device="cuda",
                alloc=lambda size: torch.arange(16, 16 + size, device="cuda"),
            )
            state.reserve(allocator)
            context = torch.arange(128, 145, device="cuda")
            parents = torch.tensor([2, 2, 0, 1], device="cuda")
            first = state.prepare_decode(context)
        forward.wait_stream(schedule)
        with torch.cuda.stream(forward):
            torch.cuda._sleep(20_000_000)
            state.advance(parents)
            state.record_selection_ready()
        with torch.cuda.stream(schedule):
            second = state.prepare_decode(context)
        schedule.synchronize()
        torch.testing.assert_close(
            second.topk_indices.cpu(), torch.tensor([[2, 0], [2, 1], [0, 2], [1, 3]])
        )
        torch.testing.assert_close(first.topk_indices.cpu(), torch.arange(4)[:, None])
        with torch.cuda.stream(schedule):
            state.release(lambda _: None)

    def test_final_selection_release_drains_both_streams(self):
        for depth in (1, 3):
            with self.subTest(output_len=depth):
                schedule, forward = torch.cuda.Stream(), torch.cuda.Stream()
                with torch.cuda.stream(schedule):
                    state = GRPagedKVState(17, 4, depth, 16)
                    state.reserve(
                        SimpleNamespace(
                            page_size=16,
                            device="cuda",
                            alloc=lambda size: torch.arange(
                                16, 16 + size, device="cuda"
                            ),
                        )
                    )
                    forward_done, metadata_done = torch.cuda.Event(), torch.cuda.Event()
                forward.wait_stream(schedule)
                with torch.cuda.stream(forward):
                    # A final selection does not call advance().
                    torch.cuda._sleep(80_000_000)
                    forward_done.record()
                    state.record_selection_ready()
                with torch.cuda.stream(schedule):
                    torch.cuda._sleep(10_000_000)
                    metadata_done.record()
                    free = Mock()
                    state.release(free)
                self.assertTrue(forward_done.query())
                self.assertTrue(metadata_done.query())
                self.assertEqual(free.call_count, int(depth > 1))
                self.assertIsNone(state._selection_ready)

    def test_context_checkpoint_waits_for_current_decode_reader(self):
        from sglang.srt.mem_cache.common import checkpoint_kv_cache

        schedule, forward = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(schedule):
            state = GRPagedKVState(64, 4, 1, 16)
            state.reserve(SimpleNamespace(page_size=16, device="cuda"))
            context = torch.ones(64, device="cuda")
            observed = torch.empty((), device="cuda")
            torch.sum(context, dim=0, out=observed)
        forward.wait_stream(schedule)
        with torch.cuda.stream(forward):
            torch.cuda._sleep(20_000_000)
            torch.sum(context, dim=0, out=observed)
            state.record_selection_ready()
        req = SimpleNamespace(
            finished=lambda: False,
            skip_radix_cache_insert=False,
            beam_group=SimpleNamespace(gr_paged_kv=state),
            extend_end=64,
        )
        cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True,
            checkpoint=lambda req, *, up_to: context.zero_(),
        )
        with torch.cuda.stream(schedule):
            checkpoint_kv_cache(req, cache)
        schedule.synchronize()
        self.assertEqual(observed.item(), 64)
        self.assertEqual(context.sum().item(), 0)
        self.assertEqual(req.prefix_len, 64)
        with torch.cuda.stream(schedule):
            state.release(lambda _: None)

    def test_graph_replay_uses_current_request_pages_and_history(self):
        backend = graph_backend("cuda", max_context_len=512)
        dim, heads, capture_width, page_size = 64, 4, 8, 16
        scale = dim**-0.5
        key_pool = torch.full(
            (4096, 1, dim), torch.nan, dtype=torch.bfloat16, device="cuda"
        )
        value_pool = torch.full_like(key_pool, torch.nan)
        query_storage = torch.zeros(
            1, capture_width, heads, dim, dtype=key_pool.dtype, device="cuda"
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=capture_width,
            gr_paged_metadata=None,
        )
        graphs, outputs = {}, {}

        for request, (context_len, width, steps) in enumerate(
            ((35, 5, 3), (257, 3, 2), (17, 5, 1), (49, 2, 3))
        ):
            with self.subTest(context=context_len, width=width, history=steps):
                bucket = 8 if width > 4 else 4
                batch.batch_size = bucket
                if bucket not in graphs:
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                query = query_storage[:, :bucket]
                q = torch.randn(width, heads, dim).bfloat16()
                context_k = torch.randn(context_len, 1, dim).bfloat16()
                context_v = torch.randn_like(context_k)
                beam_k = torch.randn(steps, width, 1, dim).bfloat16()
                beam_v = torch.randn_like(beam_k)
                ancestry = torch.randint(width, (width, steps))
                ancestry[:, -1] = torch.arange(width)
                key, value, meta = layout(
                    context_k, context_v, beam_k, beam_v, page_size, ancestry
                )
                expected = torch.empty_like(q)
                for beam in range(width):
                    indices = torch.arange(steps), ancestry[beam]
                    expected[beam : beam + 1] = dense_attention(
                        q[beam : beam + 1],
                        torch.cat((context_k, beam_k[indices])),
                        torch.cat((context_v, beam_v[indices])),
                        scale,
                    )

                # Each request occupies different physical pages in the same pool.
                offset = request * 32
                meta = replace(
                    meta,
                    context_locs=meta.context_locs.cuda() + offset * page_size,
                    context_pages=meta.context_pages.cuda() + offset,
                    beam_pages=meta.beam_pages.cuda() + offset,
                    topk_indices=meta.topk_indices.cuda(),
                    out_cache_loc=meta.out_cache_loc.cuda() + offset * page_size,
                )
                begin = offset * page_size
                key_pool.fill_(torch.nan)
                value_pool.fill_(torch.nan)
                key_pool[begin : begin + key.shape[0]].copy_(key)
                value_pool[begin : begin + value.shape[0]].copy_(value)
                query.zero_()
                query[0, :width].copy_(q)
                batch.gr_paged_metadata = meta
                backend.init_forward_metadata_out_graph(batch)
                captured = backend.forward_metadata

                if bucket not in graphs:
                    # Compile on a side stream before recording the stable inputs.
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        backend._decode_attention(
                            query, key_pool, value_pool, captured, scale
                        )
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = backend._decode_attention(
                            query, key_pool, value_pool, captured, scale
                        )
                    graphs[bucket], outputs[bucket] = graph, output
                graphs[bucket].replay()
                actual = outputs[bucket][0, :width].cpu()
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.008)
                eager = cute_decode_attention(
                    query[0, :width], key_pool, value_pool, meta, scale
                )
                torch.testing.assert_close(actual, eager.cpu(), atol=0.002, rtol=0.008)
        self.assertEqual(len(graphs), 2)

    def test_shared_parent_without_sibling_or_padding_visibility(self):
        for dim in (64, 128):
            with self.subTest(dim=dim):
                context = torch.zeros(3, 1, dim, dtype=torch.bfloat16)
                beam_k = torch.zeros(2, 2, 1, dim, dtype=torch.bfloat16)
                beam_v = torch.tensor(
                    [[2.0, 1000.0], [4.0, 8.0]], dtype=torch.bfloat16
                )[:, :, None, None].expand_as(beam_k)
                ancestry = torch.tensor([[0, 0], [0, 1]])
                key, value, meta = layout(context, context, beam_k, beam_v, 4, ancestry)
                q = torch.zeros(2, 4, dim, device="cuda", dtype=torch.bfloat16)
                actual = cute_decode_attention(q, key.cuda(), value.cuda(), meta, 1.0)
                expected = torch.tensor([1.2, 2.0], dtype=q.dtype)[:, None, None]
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(
                    actual.cpu(), expected.expand(2, 4, dim), atol=0.002, rtol=0.008
                )

    def test_pages_and_tp_match_dense_oracle(self):
        for dim in (64, 128):
            for width in (2, 5, 17):
                context_k = torch.randn(257, 4, dim).bfloat16()
                context_v = torch.randn_like(context_k)
                beam_k = torch.randn(3, width, 4, dim).bfloat16()
                beam_v = torch.randn_like(beam_k)
                q = torch.randn(width, 16, dim).bfloat16()
                ancestry = torch.stack(
                    (
                        torch.arange(width) % 2,
                        torch.zeros(width, dtype=torch.long),
                        torch.arange(width),
                    ),
                    dim=1,
                )
                expected = torch.empty_like(q)
                for beam in range(width):
                    k = torch.cat((context_k, beam_k[torch.arange(3), ancestry[beam]]))
                    v = torch.cat((context_v, beam_v[torch.arange(3), ancestry[beam]]))
                    expected[beam : beam + 1] = dense_attention(
                        q[beam : beam + 1], k, v, dim**-0.5
                    )
                q_cuda = q.cuda()
                for page_size in (1, 4, 16, 32, 128):
                    key, value, meta = layout(
                        context_k, context_v, beam_k, beam_v, page_size, ancestry
                    )
                    # Transfer before splitting heads so TP retains pool strides.
                    key_cuda, value_cuda = key.cuda(), value.cuda()
                    for tp in (1, 2, 4):
                        with self.subTest(
                            dim=dim, width=width, page_size=page_size, tp=tp
                        ):
                            outputs = []
                            for qpart, kpart, vpart in zip(
                                q_cuda.chunk(tp, 1),
                                key_cuda.chunk(tp, 1),
                                value_cuda.chunk(tp, 1),
                            ):
                                if tp > 1:
                                    self.assertFalse(qpart.is_contiguous())
                                    self.assertFalse(kpart.is_contiguous())
                                outputs.append(
                                    cute_decode_attention(
                                        qpart, kpart, vpart, meta, dim**-0.5
                                    )
                                )
                            actual = torch.cat(outputs, dim=1)
                            self.assertTrue(torch.isfinite(actual).all().item())
                            torch.testing.assert_close(
                                actual.cpu(), expected, atol=0.002, rtol=0.008
                            )

    def test_ragged_batch_and_partial_cta(self):
        context_lens, history_lens = (1, 17, 35), (1, 2, 3)
        batch, width, heads, kv_heads, dim, page_size = 3, 5, 2, 1, 64, 16
        q = torch.randn(batch, width, heads, dim).bfloat16()
        expected = torch.empty_like(q)
        context_pages = torch.zeros(batch, 3, dtype=torch.int64)
        beam_pages = torch.zeros(batch, 3, 1, dtype=torch.int64)
        ancestors = torch.zeros(batch, width, 3, dtype=torch.int64)
        keys, values, page_offset = [], [], 0
        for b, (context_len, steps) in enumerate(zip(context_lens, history_lens)):
            context_k = torch.randn(context_len, kv_heads, dim).bfloat16()
            context_v = torch.randn_like(context_k)
            beam_k = torch.randn(steps, width, kv_heads, dim).bfloat16()
            beam_v = torch.randn_like(beam_k)
            step = torch.arange(steps)
            ancestry = torch.arange(width)[:, None] // (2 ** (steps - 1 - step))
            key, value, meta = layout(
                context_k, context_v, beam_k, beam_v, page_size, ancestry
            )
            context_pages[b, : len(meta.context_pages)] = (
                meta.context_pages + page_offset
            )
            beam_pages[b, :steps] = meta.beam_pages + page_offset
            ancestors[b, :, :steps] = ancestry
            keys.append(key)
            values.append(value)
            page_offset += key.shape[0] // page_size
            for beam in range(width):
                k = torch.cat((context_k, beam_k[step, ancestry[beam]]))
                v = torch.cat((context_v, beam_v[step, ancestry[beam]]))
                expected[b, beam : beam + 1] = dense_attention(
                    q[b, beam : beam + 1], k, v, dim**-0.5
                )
        # 3 * 5 * 2 = 30 warps: the last CTA has two inactive warps.
        actual = gr_paged_decode_attention(
            q.cuda(),
            torch.cat(keys).cuda(),
            torch.cat(values).cuda(),
            context_pages.cuda(),
            beam_pages.cuda(),
            ancestors.cuda(),
            context_lens=torch.tensor(context_lens, dtype=torch.int32, device="cuda"),
            history_lens=torch.tensor(history_lens, dtype=torch.int32, device="cuda"),
            page_size=page_size,
            scale=dim**-0.5,
        )
        self.assertEqual(actual.shape, q.shape)
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.008)

    def test_decode_consumes_previously_written_kv(self):
        for dim in (64, 128):
            with self.subTest(dim=dim):
                context_k = torch.zeros(3, 1, dim, device="cuda", dtype=torch.bfloat16)
                context_v = torch.tensor(
                    [2.0, 4.0, 6.0], device="cuda", dtype=torch.bfloat16
                )[:, None, None].expand_as(context_k)
                beam_k = torch.zeros(1, 2, 1, dim, device="cuda", dtype=torch.bfloat16)
                beam_v = torch.tensor([8.0, 10.0], device="cuda", dtype=torch.bfloat16)[
                    None, :, None, None
                ].expand_as(beam_k)
                key, value, meta = layout(
                    context_k,
                    context_v,
                    beam_k,
                    beam_v,
                    16,
                    torch.tensor([[0], [1]], device="cuda"),
                )
                backend = GRPagedAttentionBackend.__new__(GRPagedAttentionBackend)
                backend.page_size = 16
                backend.token_to_kv_pool = SimpleNamespace(
                    get_kv_buffer=Mock(return_value=(key, value)), set_kv_buffer=Mock()
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE, gr_paged_metadata=meta
                )
                backend.init_forward_metadata(batch)
                layer = SimpleNamespace(
                    layer_id=0,
                    tp_q_head_num=4,
                    head_dim=dim,
                    scaling=1.0,
                    is_cross_attention=False,
                    logit_cap=0,
                    sliding_window_size=-1,
                )
                q = torch.zeros(2, 12 * dim, device="cuda", dtype=torch.bfloat16)[
                    :, : 4 * dim
                ]
                expected = torch.tensor([5.0, 5.5], dtype=q.dtype)[:, None].expand(
                    q.shape
                )
                for kv in (None, torch.full_like(beam_k[0], torch.nan)):
                    with self.subTest(missing_kv=kv is None):
                        actual = backend.forward_decode(
                            q, kv, kv, layer, batch, save_kv_cache=False
                        )
                        self.assertTrue(torch.isfinite(actual).all().item())
                        torch.testing.assert_close(
                            actual.cpu(), expected, atol=0.002, rtol=0.008
                        )
                backend.token_to_kv_pool.set_kv_buffer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
