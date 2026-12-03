"""SM120 O0 paged GR decode: warp MMA context and SIMT beam history."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator
from quack import layout_utils

_LOG2_E = 1.4426950408889634
_COMPILED = {}


def gr_paged_decode_attention(
    q,
    key_pool,
    value_pool,
    context_pages,
    beam_pages,
    ancestor_columns,
    *,
    context_lens,
    history_lens,
    page_size,
    scale,
    _workspace=None,
):
    # O0 needs no scratch; accept the shared backend's workspace interface.
    _, _, q_heads, dim = q.shape
    kv_heads = key_pool.shape[1]
    assert dim in (64, 128), "SM120 O0 supports head dimensions 64 and 128"

    out = torch.empty_like(q)

    tensors = (
        q,
        key_pool,
        value_pool,
        context_pages,
        beam_pages,
        ancestor_columns,
        context_lens,
        history_lens,
        out,
    )
    cache_key = (
        q.device,
        page_size,
        tuple((t.dtype, tuple(t.shape), tuple(t.stride())) for t in tensors),
    )
    compiled = _COMPILED.get(cache_key)
    with torch.cuda.device(q.device):
        if compiled is None:
            cute_tensors = [
                from_dlpack(
                    t.detach(),
                    assumed_align=t.element_size(),
                    use_32bit_stride=False,
                    enable_tvm_ffi=True,
                )
                for t in tensors
            ]

            kernel = _GRPagedDecodeSm120(
                dim,
                q_heads // kv_heads,
                page_size,
            )

            compiled = cute.compile(
                kernel,
                *cute_tensors,
                cutlass.Float32(scale),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _COMPILED[cache_key] = compiled

        compiled(*tensors, float(scale))

        return out


class _GRPagedDecodeSm120:
    def __init__(self, head_dim, q_heads_per_kv_head, page_size):
        self.head_dim = head_dim
        self.q_heads_per_kv_head = q_heads_per_kv_head
        self.page_size = page_size
        self.tile_m = 32
        self.tile_n = 32
        self.num_threads = 64

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        key_pool: cute.Tensor,
        value_pool: cute.Tensor,
        context_pages: cute.Tensor,
        beam_pages: cute.Tensor,
        ancestor_columns: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):

        # Explicit shared layouts: SW128 for D64/128 and SW64 for P's N32.
        kv_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        p_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 4, 3),
            0,
            cute.make_layout((8, 32), stride=(32, 1)),
        )
        sQ_layout = cute.tile_to_shape(
            kv_atom, (self.tile_m, self.head_dim), order=(0, 1)
        )
        sK_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim), order=(0, 1)
        )
        sV_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim), order=(0, 1)
        )
        sP_layout = cute.tile_to_shape(p_atom, (self.tile_m, self.tile_n), order=(0, 1))
        # Two independent warp-MMA M tiles; a four-lane group owns each row.
        tiled_mma_qk = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (2, 1, 1),
            permutation_mnk=(32, 16, 16),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (2, 1, 1),
            permutation_mnk=(32, 16, 16),
        )

        self.kernel(
            q,
            key_pool,
            value_pool,
            context_pages,
            beam_pages,
            ancestor_columns,
            context_lens,
            history_lens,
            out,
            scale,
            sQ_layout,
            sK_layout,
            sV_layout,
            sP_layout,
            tiled_mma_qk,
            tiled_mma_pv,
        ).launch(
            grid=(
                cute.ceil_div(q.shape[1], self.tile_m),
                q.shape[2],
                q.shape[0],
            ),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        key_pool: cute.Tensor,
        value_pool: cute.Tensor,
        context_pages: cute.Tensor,
        beam_pages: cute.Tensor,
        ancestor_columns: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
    ):
        allocator = SmemAllocator()

        sQ = allocator.allocate_tensor(
            cutlass.BFloat16,
            sQ_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_layout.inner,
        )

        sK = allocator.allocate_tensor(
            cutlass.BFloat16,
            sK_layout.outer,
            byte_alignment=1024,
            swizzle=sK_layout.inner,
        )

        sV = allocator.allocate_tensor(
            cutlass.BFloat16,
            sV_layout.outer,
            byte_alignment=1024,
            swizzle=sV_layout.inner,
        )

        sP = allocator.allocate_tensor(
            cutlass.BFloat16,
            sP_layout.outer,
            byte_alignment=1024,
            swizzle=sP_layout.inner,
        )

        sVt = cute.make_tensor(
            sV.iterator,
            cute.select(sV.layout, mode=[1, 0]),
        )

        beam_tile, head, batch = cute.arch.block_idx()
        thread_idx, _, _ = cute.arch.thread_idx()

        beam_begin = beam_tile * self.tile_m
        kv_head = head // self.q_heads_per_kv_head

        context_len = context_lens[batch]
        history_len = history_lens[batch]

        for i in cutlass.range(
            self.tile_m * self.head_dim // self.num_threads, unroll_full=True
        ):
            linear = thread_idx + i * self.num_threads

            local_beam = linear // self.head_dim
            dim = linear % self.head_dim
            beam = beam_begin + local_beam

            q_value = cutlass.BFloat16(0.0)
            if beam < q.shape[1]:
                q_value = q[batch, beam, head, dim]

            sQ[local_beam, dim] = q_value

        cute.arch.sync_threads()

        # Warp MMA takes register operands. Q stays resident; the K/P/V
        # register operands reuse K16 slice 0 on every reduction iteration.
        thr_mma_qk = tiled_mma_qk.get_slice(thread_idx)
        thr_mma_pv = tiled_mma_pv.get_slice(thread_idx)
        shared_q = thr_mma_qk.partition_A(sQ)
        shared_k = thr_mma_qk.partition_B(sK)
        shared_p = thr_mma_pv.partition_A(sP)
        shared_v = thr_mma_pv.partition_B(sVt)
        fragment_q = thr_mma_qk.make_fragment_A(shared_q)
        fragment_k = thr_mma_qk.make_fragment_B(shared_k)
        fragment_p = thr_mma_pv.make_fragment_A(shared_p)
        fragment_v = thr_mma_pv.make_fragment_B(shared_v)
        smem_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
        cute.copy(smem_copy, shared_q, fragment_q)

        score_coordinates = tiled_mma_qk.get_slice(thread_idx).partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        )
        output_coordinates = tiled_mma_pv.get_slice(thread_idx).partition_C(
            cute.make_identity_tensor((self.tile_m, self.head_dim))
        )
        scores = cute.make_rmem_tensor(score_coordinates.shape, cutlass.Float32)
        accum = cute.make_rmem_tensor(output_coordinates.shape, cutlass.Float32)
        accum.fill(0.0)
        scores_mn = layout_utils.reshape_acc_to_mn(scores)
        accum_mn = layout_utils.reshape_acc_to_mn(accum)
        score_coordinates_mn = layout_utils.reshape_acc_to_mn(score_coordinates)
        output_coordinates_mn = layout_utils.reshape_acc_to_mn(output_coordinates)

        num_rows = cute.size(accum_mn, mode=[0])
        num_score_columns = cute.size(scores_mn, mode=[1])
        num_output_columns = cute.size(accum_mn, mode=[1])
        row_max = cute.make_rmem_tensor((num_rows,), cutlass.Float32)
        row_sum = cute.make_rmem_tensor((num_rows,), cutlass.Float32)
        row_max.fill(-cutlass.Float32.inf)
        row_sum.fill(0.0)

        for context_tile in cutlass.range(cute.ceil_div(context_len, self.tile_n)):
            context_begin = context_tile * self.tile_n
            for i in cutlass.range(
                self.tile_n * self.head_dim // self.num_threads, unroll_full=True
            ):
                linear = thread_idx + i * self.num_threads
                local_token = linear // self.head_dim
                dim = linear % self.head_dim
                token = context_begin + local_token
                key_value = cutlass.BFloat16(0.0)
                value_value = cutlass.BFloat16(0.0)
                if token < context_len:
                    page = cutlass.Int64(context_pages[batch, token // self.page_size])
                    slot = page * cutlass.Int64(self.page_size) + cutlass.Int64(
                        token % self.page_size
                    )
                    key_value = key_pool[slot, kv_head, dim]
                    value_value = value_pool[slot, kv_head, dim]
                # Zero V too: masked probabilities must never multiply NaN padding.
                sK[local_token, dim] = key_value
                sV[local_token, dim] = value_value
            cute.arch.sync_threads()

            scores.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(shared_q, mode=[2])):
                cute.copy(smem_copy, shared_k[None, None, k], fragment_k[None, None, 0])
                cute.gemm(
                    tiled_mma_qk,
                    scores,
                    fragment_q[None, None, k],
                    fragment_k[None, None, 0],
                    scores,
                )

            for r in cutlass.range_constexpr(num_rows):
                local_beam = score_coordinates_mn[r, 0][0]
                beam = beam_begin + local_beam
                new_max = row_max[r]
                for c in cutlass.range_constexpr(num_score_columns):
                    token = context_begin + score_coordinates_mn[r, c][1]
                    score = -cutlass.Float32.inf
                    if beam < q.shape[1] and token < context_len:
                        score = scores_mn[r, c] * scale
                    scores_mn[r, c] = score
                    new_max = cute.arch.fmax(new_max, score)
                for i in cutlass.range_constexpr(2):
                    new_max = cute.arch.fmax(
                        new_max,
                        cute.arch.shuffle_sync_bfly(new_max, offset=1 << i),
                    )
                safe_max = new_max
                if new_max == -cutlass.Float32.inf:
                    safe_max = cutlass.Float32(0.0)
                old_weight = cute.math.exp2((row_max[r] - safe_max) * _LOG2_E)
                tile_sum = cutlass.Float32(0.0)
                for c in cutlass.range_constexpr(num_score_columns):
                    weight = cute.math.exp2((scores_mn[r, c] - safe_max) * _LOG2_E)
                    column = score_coordinates_mn[r, c][1]
                    sP[local_beam, column] = cutlass.BFloat16(weight)
                    tile_sum += weight
                # Reduce only this tile; previous row_sum is already replicated.
                for i in cutlass.range_constexpr(2):
                    tile_sum += cute.arch.shuffle_sync_bfly(tile_sum, offset=1 << i)
                row_sum[r] = row_sum[r] * old_weight + tile_sum
                row_max[r] = new_max
                for c in cutlass.range_constexpr(num_output_columns):
                    accum_mn[r, c] = accum_mn[r, c] * old_weight

            cute.arch.sync_threads()
            for k in cutlass.range_constexpr(cute.size(shared_p, mode=[2])):
                cute.copy(smem_copy, shared_p[None, None, k], fragment_p[None, None, 0])
                cute.copy(smem_copy, shared_v[None, None, k], fragment_v[None, None, 0])
                cute.gemm(
                    tiled_mma_pv,
                    accum,
                    fragment_p[None, None, 0],
                    fragment_v[None, None, 0],
                    accum,
                )
            # All shared-memory consumers finish before the next tile overwrites it.
            cute.arch.sync_threads()

        # Four threads share a beam row. Its short, private history stays SIMT.
        quad_lane = thread_idx % 4
        for history_step in cutlass.range(history_len):
            for r in cutlass.range_constexpr(num_rows):
                local_beam = output_coordinates_mn[r, 0][0]
                beam = beam_begin + local_beam
                slot = cutlass.Int64(0)
                score = cutlass.Float32(0.0)
                if beam < q.shape[1]:
                    column = cutlass.Int64(ancestor_columns[batch, beam, history_step])
                    page = cutlass.Int64(
                        beam_pages[batch, history_step, column // self.page_size]
                    )
                    slot = (
                        page * cutlass.Int64(self.page_size) + column % self.page_size
                    )
                    for k in cutlass.range_constexpr(self.head_dim // 4):
                        dim = quad_lane + k * 4
                        score += cutlass.Float32(sQ[local_beam, dim]) * cutlass.Float32(
                            key_pool[slot, kv_head, dim]
                        )
                # Keep shuffles outside the tail-beam predicate.
                for i in cutlass.range_constexpr(2):
                    score += cute.arch.shuffle_sync_bfly(score, offset=1 << i)
                score *= scale
                if beam < q.shape[1]:
                    new_max = cute.arch.fmax(row_max[r], score)
                    old_weight = cute.math.exp2((row_max[r] - new_max) * _LOG2_E)
                    token_weight = cute.math.exp2((score - new_max) * _LOG2_E)
                    row_sum[r] = row_sum[r] * old_weight + token_weight
                    row_max[r] = new_max
                    for c in cutlass.range_constexpr(num_output_columns):
                        dim = output_coordinates_mn[r, c][1]
                        value = cutlass.Float32(value_pool[slot, kv_head, dim])
                        accum_mn[r, c] = (
                            accum_mn[r, c] * old_weight + token_weight * value
                        )

        for r in cutlass.range_constexpr(num_rows):
            beam = beam_begin + output_coordinates_mn[r, 0][0]
            if beam < q.shape[1]:
                inv_sum = cutlass.Float32(0.0)
                if row_sum[r] > 0.0:
                    inv_sum = cutlass.Float32(1.0) / row_sum[r]
                for c in cutlass.range_constexpr(num_output_columns):
                    dim = output_coordinates_mn[r, c][1]
                    out[batch, beam, head, dim] = cutlass.BFloat16(
                        accum_mn[r, c] * inv_sum
                    )
