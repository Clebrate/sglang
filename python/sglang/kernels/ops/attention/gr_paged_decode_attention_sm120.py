"""SM120 GR decode with cooperative and warp-specialized attention tiles."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator
from quack import layout_utils

_LOG2_E = 1.4426950408889634
_SPLIT_WAVES = 1
# Empirical N64 context-work target; not a proven optimal split size.
_CONTEXT_TOKENS_PER_SPLIT = 1024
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
    batch, width, q_heads, dim = q.shape
    kv_heads = key_pool.shape[1]
    assert dim in (64, 128), "SM120 supports head dimensions 64 and 128"

    inputs = (
        q,
        key_pool,
        value_pool,
        context_pages,
        beam_pages,
        ancestor_columns,
        context_lens,
        history_lens,
    )
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    context_capacity = context_pages.shape[1] * page_size
    split_cap = min(16, max(1, context_capacity // 256))
    large_ctas = batch * q_heads * ((width + 63) // 64)
    large_need = (2 * sm_count + large_ctas - 1) // large_ctas
    tile_m = 32 if large_need > split_cap else 64
    num_ctas = batch * q_heads * ((width + tile_m - 1) // tile_m)
    target_ctas = int(sm_count * (2 if tile_m == 32 else _SPLIT_WAVES))
    needed_splits = max(
        1,
        (target_ctas + num_ctas - 1) // num_ctas,
        (context_capacity + _CONTEXT_TOKENS_PER_SPLIT - 1) // _CONTEXT_TOKENS_PER_SPLIT,
    )
    # Preserve the original two-wave policy as an upper bound on splitting.
    parallelism_cap = max(1, (2 * sm_count + num_ctas - 1) // num_ctas)
    # Keep at least 256 context tokens per split at full capacity.
    num_splits = min(
        split_cap,
        1 << (needed_splits - 1).bit_length(),
        1 << (parallelism_cap - 1).bit_length(),
    )
    tma_kv = (
        page_size == 16
        and dim in (64, 128)
        and all(
            t.dtype == torch.bfloat16
            and t.data_ptr() % 16 == 0
            and t.stride(-1) == 1
            and all(0 < n <= 2**31 for n in t.shape)
            and all(
                0 < s * t.element_size() < 2**40 and s * t.element_size() % 16 == 0
                for s in t.stride()[:-1]
            )
            for t in (key_pool, value_pool)
        )
    )
    # Empirical screen heuristic; this parallelism boundary is not proven optimal.
    tile_n = (
        tile_m // 2 if tma_kv and tile_m == 64 and large_ctas < 2 * sm_count else tile_m
    )
    # Measured long-context region: keep two pipelined history/context splits.
    if (
        tma_kv
        and tile_m == 64
        and dim == 128
        and context_capacity >= 4096
        and 2 * sm_count <= large_ctas < 3 * sm_count
        and ancestor_columns.shape[-1] > 1
    ):
        num_splits = max(num_splits, 2)
        tile_n = 32
    if tma_kv and dim == 128 and width >= 128:
        wide_ctas = batch * q_heads * ((width + 127) // 128)
        best_efficiency = -1.0
        wide_splits = 1
        for candidate_splits in range(1, min(8, split_cap) + 1):
            total_ctas = wide_ctas * candidate_splits
            waves = (total_ctas + sm_count - 1) // sm_count
            efficiency = total_ctas / (waves * sm_count)
            if efficiency > best_efficiency:
                best_efficiency = efficiency
                wide_splits = candidate_splits
            if efficiency >= 0.8:
                wide_splits = candidate_splits
                break
        if wide_splits > 1 or best_efficiency >= 0.8:
            tile_m, tile_n, num_splits = 128, 64, wide_splits
    cache_key = (
        q.device,
        page_size,
        num_splits,
        tma_kv,
        (tile_m, tile_n),
        tuple((t.dtype, tuple(t.shape), tuple(t.stride())) for t in inputs),
    )
    compiled = _COMPILED.get(cache_key)
    with torch.cuda.device(q.device):
        out = torch.empty_like(q)
        partials = out
        if num_splits > 1:
            workspace = _workspace
            if torch.cuda.is_current_stream_capturing():
                workspace = None
            workspace_key = (cache_key, torch.cuda.current_stream().cuda_stream)
            partials = workspace.get(workspace_key) if workspace is not None else None
            if partials is None:
                partials = torch.empty(
                    (batch, width, q_heads, num_splits, dim + 4),
                    dtype=torch.float32,
                    device=q.device,
                )
                if workspace is not None:
                    workspace[workspace_key] = partials
        tensors = (*inputs, partials, out)
        if compiled is None:
            cute_tensors = [
                from_dlpack(
                    t.detach(),
                    assumed_align=16 if tma_kv and i in (1, 2) else t.element_size(),
                    use_32bit_stride=False,
                    enable_tvm_ffi=True,
                )
                for i, t in enumerate(tensors)
            ]

            kernel = _GRPagedDecodeSm120(
                dim,
                q_heads // kv_heads,
                page_size,
                num_splits,
                tma_kv,
                tile_m,
                tile_n,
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
    def __init__(
        self,
        head_dim,
        q_heads_per_kv_head,
        page_size,
        num_splits,
        tma_kv,
        tile_m=64,
        tile_n=64,
    ):
        self.head_dim = head_dim
        self.q_heads_per_kv_head = q_heads_per_kv_head
        self.page_size = page_size
        self.num_splits = num_splits
        self.tma_kv = tma_kv
        self.warp_specialized = tma_kv and tile_n < tile_m
        self.combine_group_bits = (num_splits - 1).bit_length()
        self.combine_group_size = 1 << self.combine_group_bits
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.consumer_threads = 2 * tile_m
        self.consumer_warps = self.consumer_threads // 32
        self.num_threads = self.consumer_threads + (32 if self.warp_specialized else 0)
        self.num_stages = 2 if self.warp_specialized else 1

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
        partials: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        # Explicit shared layouts: SW128 for D64/128; P stays in registers.
        kv_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        sQ_layout = cute.tile_to_shape(
            kv_atom, (self.tile_m, self.head_dim), order=(0, 1)
        )
        sK_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim, self.num_stages), order=(0, 1, 2)
        )
        sV_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim, self.num_stages), order=(0, 1, 2)
        )
        tma_atom_k, tma_key = None, None
        tma_atom_v, tma_value = None, None
        if cutlass.const_expr(self.tma_kv):
            # Each SW128 box holds one physical page and 64 BF16 channels.
            tma_layout = cute.tile_to_shape(kv_atom, (16, 64), order=(0, 1))
            tma_atom_k, tma_key = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(
                    key_pool.iterator, cute.select(key_pool.layout, [0, 2, 1])
                ),
                tma_layout,
                (16, 64),
            )
            tma_atom_v, tma_value = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(
                    value_pool.iterator, cute.select(value_pool.layout, [0, 2, 1])
                ),
                tma_layout,
                (16, 64),
            )
        # Each warp owns an independent M tile; a four-lane group owns each row.
        tiled_mma_qk = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (self.consumer_warps, 1, 1),
            permutation_mnk=(self.tile_m, 16, 16),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (self.consumer_warps, 1, 1),
            permutation_mnk=(self.tile_m, 16, 16),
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
            partials,
            out,
            scale,
            sQ_layout,
            sK_layout,
            sV_layout,
            tiled_mma_qk,
            tiled_mma_pv,
            tma_atom_k,
            tma_key,
            tma_atom_v,
            tma_value,
        ).launch(
            grid=(
                cute.ceil_div(q.shape[1], self.tile_m),
                q.shape[2],
                q.shape[0] * self.num_splits,
            ),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )
        if cutlass.const_expr(self.num_splits > 1):
            self.combine(partials, out).launch(
                grid=(cute.ceil_div(q.shape[1], 4), q.shape[2], q.shape[0]),
                block=(128, 1, 1),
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
        partials: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_k,
        tma_key,
        tma_atom_v,
        tma_value,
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

        sVt = cute.make_tensor(
            sV.iterator,
            cute.select(sV.layout, mode=[1, 0, 2]),
        )

        beam_tile, head, batch_split = cute.arch.block_idx()
        batch = batch_split // self.num_splits
        split = batch_split % self.num_splits
        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // 32)
        context_barriers = None
        empty_barriers = None
        if cutlass.const_expr(self.tma_kv):
            context_barriers = allocator.allocate_array(cutlass.Uint64, self.num_stages)
            if cutlass.const_expr(self.warp_specialized):
                empty_barriers = allocator.allocate_array(
                    cutlass.Uint64, self.num_stages
                )
            if thread_idx < 32:
                with cute.arch.elect_one():
                    for stage in cutlass.range_constexpr(self.num_stages):
                        cute.arch.mbarrier_init(context_barriers + stage, 1)
                        if cutlass.const_expr(self.warp_specialized):
                            cute.arch.mbarrier_init(
                                empty_barriers + stage, self.consumer_warps
                            )
                cpasync.prefetch_descriptor(tma_atom_k)
                cpasync.prefetch_descriptor(tma_atom_v)
            cute.arch.mbarrier_init_fence()

        beam_begin = beam_tile * self.tile_m
        kv_head = head // self.q_heads_per_kv_head

        context_len = context_lens[batch]
        history_len = history_lens[batch]

        context_tiles = cute.ceil_div(context_len, self.tile_n)
        first_tile = context_tiles * split // self.num_splits
        last_tile = context_tiles * (split + 1) // self.num_splits

        if warp_idx < self.consumer_warps:
            for i in cutlass.range(
                self.tile_m * self.head_dim // self.consumer_threads, unroll_full=True
            ):
                linear = thread_idx + i * self.consumer_threads

                local_beam = linear // self.head_dim
                dim = linear % self.head_dim
                beam = beam_begin + local_beam

                q_value = cutlass.BFloat16(0.0)
                if beam < q.shape[1]:
                    q_value = q[batch, beam, head, dim]

                sQ[local_beam, dim] = q_value

        cute.arch.sync_threads()

        if cutlass.const_expr(self.warp_specialized):
            if warp_idx >= self.consumer_warps:
                # A single warp owns page lookup and the full/empty KV pipeline.
                producer_lane = thread_idx % 32
                for context_tile in cutlass.range(first_tile, last_tile):
                    local_tile = context_tile - first_tile
                    write_stage = local_tile % self.num_stages
                    empty_phase = (local_tile // self.num_stages) % 2 ^ 1
                    cute.arch.mbarrier_wait(empty_barriers + write_stage, empty_phase)
                    context_begin = context_tile * self.tile_n
                    if context_begin + self.tile_n <= context_len:
                        self.issue_context_tma(
                            sK[None, None, write_stage],
                            sV[None, None, write_stage],
                            context_pages,
                            batch,
                            kv_head,
                            context_begin,
                            tma_atom_k,
                            tma_key,
                            tma_atom_v,
                            tma_value,
                            context_barriers + write_stage,
                        )
                    else:
                        # Wide-tile consumers fill the tail after acquiring this stage.
                        if cutlass.const_expr(self.tile_m != 128):
                            # Publish a scalar, zero-filled tail through the same FULL generation.
                            for i in cutlass.range(self.tile_n * self.head_dim // 32):
                                linear = producer_lane + i * 32
                                local_token = linear // self.head_dim
                                dim = linear % self.head_dim
                                token = context_begin + local_token
                                key_value = cutlass.BFloat16(0.0)
                                value_value = cutlass.BFloat16(0.0)
                                if token < context_len:
                                    page = cutlass.Int64(
                                        context_pages[batch, token // self.page_size]
                                    )
                                    slot = page * cutlass.Int64(
                                        self.page_size
                                    ) + cutlass.Int64(token % self.page_size)
                                    key_value = key_pool[slot, kv_head, dim]
                                    value_value = value_pool[slot, kv_head, dim]
                                sK[local_token, dim, write_stage] = key_value
                                sV[local_token, dim, write_stage] = value_value
                            cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(context_barriers + write_stage)

        if warp_idx < self.consumer_warps:
            # Warp MMA takes register operands. P stays resident; Q/K/V
            # register operands reuse K16 slice 0 on every reduction iteration.
            thr_mma_qk = tiled_mma_qk.get_slice(thread_idx)
            thr_mma_pv = tiled_mma_pv.get_slice(thread_idx)
            shared_q = thr_mma_qk.partition_A(sQ)
            shared_k = thr_mma_qk.partition_B(sK[None, None, 0])
            shared_v = thr_mma_pv.partition_B(sVt[None, None, 0])
            fragment_q = thr_mma_qk.make_fragment_A(shared_q)
            fragment_k = thr_mma_qk.make_fragment_B(shared_k)
            fragment_v = thr_mma_pv.make_fragment_B(shared_v)
            smem_atom_q = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            smem_atom_k = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            smem_atom_v = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
            )
            smem_copy_q = cute.make_tiled_copy_A(smem_atom_q, tiled_mma_qk).get_slice(
                thread_idx
            )
            smem_copy_k = cute.make_tiled_copy_B(smem_atom_k, tiled_mma_qk).get_slice(
                thread_idx
            )
            smem_copy_v = cute.make_tiled_copy_B(smem_atom_v, tiled_mma_pv).get_slice(
                thread_idx
            )
            shared_q_copy = smem_copy_q.partition_S(sQ)
            fragment_q_copy = smem_copy_q.retile(fragment_q)
            fragment_k_copy = smem_copy_k.retile(fragment_k)
            fragment_v_copy = smem_copy_v.retile(fragment_v)

            score_coordinates = tiled_mma_qk.get_slice(thread_idx).partition_C(
                cute.make_identity_tensor((self.tile_m, self.tile_n))
            )
            output_coordinates = tiled_mma_pv.get_slice(thread_idx).partition_C(
                cute.make_identity_tensor((self.tile_m, self.head_dim))
            )
            scores = cute.make_rmem_tensor(score_coordinates.shape, cutlass.Float32)
            rP = cute.make_rmem_tensor(score_coordinates.shape, cutlass.BFloat16)
            p_mma = layout_utils.reshape_acc_to_frgA(rP)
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

            if cutlass.const_expr(
                self.warp_specialized
                and self.tile_m == 128
                and q.shape[1] % self.tile_m == 0
            ):
                # Process complete tiles with no per-tile scalar-tail branch.
                full_last_tile = cutlass.min(last_tile, context_len // self.tile_n)
                if first_tile < full_last_tile:
                    # Peel only the first complete tile of this split.
                    context_tile = first_tile
                    context_begin = context_tile * self.tile_n
                    local_tile = context_tile - first_tile
                    read_stage = local_tile % self.num_stages
                    stage_k = sK[None, None, read_stage]
                    stage_v = sV[None, None, read_stage]
                    stage_vt = sVt[None, None, read_stage]
                    phase = (local_tile // self.num_stages) % 2
                    cute.arch.mbarrier_wait(context_barriers + read_stage, phase)
                    self.consume_context_tile(
                        q,
                        context_begin,
                        context_len,
                        beam_begin,
                        scale,
                        stage_k,
                        stage_vt,
                        shared_q,
                        shared_q_copy,
                        smem_copy_q,
                        smem_copy_k,
                        smem_copy_v,
                        tiled_mma_qk,
                        tiled_mma_pv,
                        fragment_q,
                        fragment_k,
                        fragment_v,
                        fragment_q_copy,
                        fragment_k_copy,
                        fragment_v_copy,
                        scores,
                        rP,
                        p_mma,
                        accum,
                        row_max,
                        row_sum,
                        score_coordinates_mn,
                        True,
                        True,
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty_barriers + read_stage)
                    for context_tile in cutlass.range(first_tile + 1, full_last_tile):
                        context_begin = context_tile * self.tile_n
                        local_tile = context_tile - first_tile
                        read_stage = local_tile % self.num_stages
                        stage_k = sK[None, None, read_stage]
                        stage_v = sV[None, None, read_stage]
                        stage_vt = sVt[None, None, read_stage]
                        phase = (local_tile // self.num_stages) % 2
                        cute.arch.mbarrier_wait(context_barriers + read_stage, phase)
                        self.consume_context_tile(
                            q,
                            context_begin,
                            context_len,
                            beam_begin,
                            scale,
                            stage_k,
                            stage_vt,
                            shared_q,
                            shared_q_copy,
                            smem_copy_q,
                            smem_copy_k,
                            smem_copy_v,
                            tiled_mma_qk,
                            tiled_mma_pv,
                            fragment_q,
                            fragment_k,
                            fragment_v,
                            fragment_q_copy,
                            fragment_k_copy,
                            fragment_v_copy,
                            scores,
                            rP,
                            p_mma,
                            accum,
                            row_max,
                            row_sum,
                            score_coordinates_mn,
                            True,
                            False,
                        )
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(empty_barriers + read_stage)
                if full_last_tile < last_tile:
                    context_tile = full_last_tile
                    context_begin = context_tile * self.tile_n
                    local_tile = context_tile - first_tile
                    read_stage = local_tile % self.num_stages
                    stage_k = sK[None, None, read_stage]
                    stage_v = sV[None, None, read_stage]
                    stage_vt = sVt[None, None, read_stage]
                    phase = (local_tile // self.num_stages) % 2
                    cute.arch.mbarrier_wait(context_barriers + read_stage, phase)
                    for i in cutlass.range(
                        self.tile_n * self.head_dim // self.consumer_threads,
                        unroll_full=True,
                    ):
                        linear = thread_idx + i * self.consumer_threads
                        local_token = linear // self.head_dim
                        dim = linear % self.head_dim
                        token = context_begin + local_token
                        key_value = cutlass.BFloat16(0.0)
                        value_value = cutlass.BFloat16(0.0)
                        if token < context_len:
                            page = cutlass.Int64(
                                context_pages[batch, token // self.page_size]
                            )
                            slot = page * cutlass.Int64(self.page_size) + cutlass.Int64(
                                token % self.page_size
                            )
                            key_value = key_pool[slot, kv_head, dim]
                            value_value = value_pool[slot, kv_head, dim]
                        # A masked probability must never multiply NaN padding.
                        stage_k[local_token, dim] = key_value
                        stage_v[local_token, dim] = value_value
                    # Only consumers participate; the producer may already be done.
                    cute.arch.barrier(
                        barrier_id=1,
                        number_of_threads=self.consumer_threads,
                    )
                    self.consume_context_tile(
                        q,
                        context_begin,
                        context_len,
                        beam_begin,
                        scale,
                        stage_k,
                        stage_vt,
                        shared_q,
                        shared_q_copy,
                        smem_copy_q,
                        smem_copy_k,
                        smem_copy_v,
                        tiled_mma_qk,
                        tiled_mma_pv,
                        fragment_q,
                        fragment_k,
                        fragment_v,
                        fragment_q_copy,
                        fragment_k_copy,
                        fragment_v_copy,
                        scores,
                        rP,
                        p_mma,
                        accum,
                        row_max,
                        row_sum,
                        score_coordinates_mn,
                        False,
                        False,
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty_barriers + read_stage)
            else:
                for context_tile in cutlass.range(first_tile, last_tile):
                    context_begin = context_tile * self.tile_n
                    local_tile = context_tile - first_tile
                    read_stage = local_tile % self.num_stages
                    stage_k = sK[None, None, read_stage]
                    stage_v = sV[None, None, read_stage]
                    if cutlass.const_expr(self.warp_specialized):
                        phase = (local_tile // self.num_stages) % 2
                        cute.arch.mbarrier_wait(context_barriers + read_stage, phase)
                        if cutlass.const_expr(self.tile_m == 128):
                            if context_begin + self.tile_n > context_len:
                                for i in cutlass.range(
                                    self.tile_n
                                    * self.head_dim
                                    // self.consumer_threads,
                                    unroll_full=True,
                                ):
                                    linear = thread_idx + i * self.consumer_threads
                                    local_token = linear // self.head_dim
                                    dim = linear % self.head_dim
                                    token = context_begin + local_token
                                    key_value = cutlass.BFloat16(0.0)
                                    value_value = cutlass.BFloat16(0.0)
                                    if token < context_len:
                                        page = cutlass.Int64(
                                            context_pages[
                                                batch, token // self.page_size
                                            ]
                                        )
                                        slot = page * cutlass.Int64(
                                            self.page_size
                                        ) + cutlass.Int64(token % self.page_size)
                                        key_value = key_pool[slot, kv_head, dim]
                                        value_value = value_pool[slot, kv_head, dim]
                                    # A masked probability must never multiply NaN padding.
                                    stage_k[local_token, dim] = key_value
                                    stage_v[local_token, dim] = value_value
                                # Only consumers participate; the producer may already be done.
                                cute.arch.barrier(
                                    barrier_id=1,
                                    number_of_threads=self.consumer_threads,
                                )
                    else:
                        scalar_needed = cutlass.Boolean(True)
                        if cutlass.const_expr(self.tma_kv):
                            scalar_needed = context_begin + self.tile_n > context_len
                            if not scalar_needed:
                                if warp_idx == 0:
                                    self.issue_context_tma(
                                        stage_k,
                                        stage_v,
                                        context_pages,
                                        batch,
                                        kv_head,
                                        context_begin,
                                        tma_atom_k,
                                        tma_key,
                                        tma_atom_v,
                                        tma_value,
                                        context_barriers + read_stage,
                                    )
                        if scalar_needed:
                            for i in cutlass.range(
                                self.tile_n * self.head_dim // self.consumer_threads,
                                unroll_full=True,
                            ):
                                linear = thread_idx + i * self.consumer_threads
                                local_token = linear // self.head_dim
                                dim = linear % self.head_dim
                                token = context_begin + local_token
                                key_value = cutlass.BFloat16(0.0)
                                value_value = cutlass.BFloat16(0.0)
                                if token < context_len:
                                    page = cutlass.Int64(
                                        context_pages[batch, token // self.page_size]
                                    )
                                    slot = page * cutlass.Int64(
                                        self.page_size
                                    ) + cutlass.Int64(token % self.page_size)
                                    key_value = key_pool[slot, kv_head, dim]
                                    value_value = value_pool[slot, kv_head, dim]
                                # A masked probability must never multiply NaN padding.
                                stage_k[local_token, dim] = key_value
                                stage_v[local_token, dim] = value_value
                        if cutlass.const_expr(self.tma_kv):
                            if not scalar_needed:
                                phase = (local_tile // self.num_stages) % 2
                                cute.arch.mbarrier_wait(
                                    context_barriers + read_stage, phase
                                )
                        cute.arch.sync_threads()

                    shared_k_copy = smem_copy_k.partition_S(stage_k)
                    shared_v_copy = smem_copy_v.partition_S(sVt[None, None, read_stage])
                    scores.fill(0.0)
                    for k in cutlass.range_constexpr(cute.size(shared_q, mode=[2])):
                        cute.copy(
                            smem_copy_q,
                            shared_q_copy[None, None, k],
                            fragment_q_copy[None, None, 0],
                        )
                        cute.copy(
                            smem_copy_k,
                            shared_k_copy[None, None, k],
                            fragment_k_copy[None, None, 0],
                        )
                        cute.gemm(
                            tiled_mma_qk,
                            scores,
                            fragment_q[None, None, 0],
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
                            weight = cute.math.exp2(
                                (scores_mn[r, c] - safe_max) * _LOG2_E
                            )
                            scores_mn[r, c] = weight
                            tile_sum += weight
                        # Wide-tile context sums stay lane-private until all tiles finish.
                        if cutlass.const_expr(self.tile_m != 128):
                            for i in cutlass.range_constexpr(2):
                                tile_sum += cute.arch.shuffle_sync_bfly(
                                    tile_sum, offset=1 << i
                                )
                        row_sum[r] = row_sum[r] * old_weight + tile_sum
                        row_max[r] = new_max
                        for c in cutlass.range_constexpr(num_output_columns):
                            accum_mn[r, c] = accum_mn[r, c] * old_weight

                    rP.store(scores.load().to(cutlass.BFloat16))
                    for k in cutlass.range_constexpr(cute.size(p_mma, mode=[2])):
                        cute.copy(
                            smem_copy_v,
                            shared_v_copy[None, None, k],
                            fragment_v_copy[None, None, 0],
                        )
                        cute.gemm(
                            tiled_mma_pv,
                            accum,
                            p_mma[None, None, k],
                            fragment_v[None, None, 0],
                            accum,
                        )
                    if cutlass.const_expr(self.warp_specialized):
                        # Each consumer warp releases this stage after its final shared read.
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(empty_barriers + read_stage)
                    else:
                        cute.arch.sync_threads()

            if cutlass.const_expr(self.tile_m == 128):
                # Reduce context once before history, including both full and tail tiles.
                for r in cutlass.range_constexpr(num_rows):
                    for i in cutlass.range_constexpr(2):
                        row_sum[r] += cute.arch.shuffle_sync_bfly(
                            row_sum[r], offset=1 << i
                        )

            # Four threads share a beam row. Its short, private history stays SIMT.
            quad_lane = thread_idx % 4
            for history_step in cutlass.range(split, history_len, self.num_splits):
                for r in cutlass.range_constexpr(num_rows):
                    local_beam = output_coordinates_mn[r, 0][0]
                    beam = beam_begin + local_beam
                    slot = cutlass.Int64(0)
                    score = cutlass.Float32(0.0)
                    if beam < q.shape[1]:
                        column = cutlass.Int64(
                            ancestor_columns[batch, beam, history_step]
                        )
                        page = cutlass.Int64(
                            beam_pages[batch, history_step, column // self.page_size]
                        )
                        slot = (
                            page * cutlass.Int64(self.page_size)
                            + column % self.page_size
                        )
                        if cutlass.const_expr(self.warp_specialized):
                            # Warm history V without retaining its values across QK.
                            prefetch_ptr = value_pool.iterator + cute.crd2idx(
                                (slot, kv_head, quad_lane * (self.head_dim // 4)),
                                value_pool.layout,
                            )
                            llvm.inline_asm(
                                None,
                                [prefetch_ptr.toint().ir_value()],
                                "prefetch.global.L1 [$0];",
                                "l,~{memory}",
                                has_side_effects=True,
                                is_align_stack=False,
                                asm_dialect=llvm.AsmDialect.AD_ATT,
                            )
                        for k in cutlass.range_constexpr(self.head_dim // 4):
                            dim = quad_lane + k * 4
                            score += cutlass.Float32(
                                sQ[local_beam, dim]
                            ) * cutlass.Float32(key_pool[slot, kv_head, dim])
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
                if cutlass.const_expr(self.num_splits == 1):
                    if beam < q.shape[1]:
                        inv_sum = cutlass.Float32(0.0)
                        if row_sum[r] > 0.0:
                            inv_sum = cutlass.Float32(1.0) / row_sum[r]
                        for c in cutlass.range_constexpr(num_output_columns):
                            dim = output_coordinates_mn[r, c][1]
                            out[batch, beam, head, dim] = cutlass.BFloat16(
                                accum_mn[r, c] * inv_sum
                            )
                else:
                    if beam < q.shape[1]:
                        if quad_lane == 0:
                            partial_ptr = partials.iterator + cute.crd2idx(
                                (batch, beam, head, split, 0), partials.layout
                            )
                            llvm.inline_asm(
                                None,
                                [
                                    partial_ptr.toint().ir_value(),
                                    cutlass.Float32(row_max[r]).ir_value(),
                                    cutlass.Float32(row_sum[r]).ir_value(),
                                    cutlass.Float32(0.0).ir_value(),
                                    cutlass.Float32(0.0).ir_value(),
                                ],
                                "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
                                "l,f,f,f,f,~{memory}",
                                has_side_effects=True,
                                is_align_stack=False,
                                asm_dialect=llvm.AsmDialect.AD_ATT,
                            )
                    # Exchange two adjacent-column pairs with lane xor 1.
                    # All lanes shuffle, including inactive-beam quads in a tail CTA.
                    odd_lane = quad_lane % 2 == 1
                    for c in cutlass.range_constexpr(num_output_columns // 4):
                        column = c * 4
                        send0 = accum_mn[r, column + 2]
                        send1 = accum_mn[r, column + 3]
                        if odd_lane:
                            send0 = accum_mn[r, column]
                            send1 = accum_mn[r, column + 1]
                        received0 = cute.arch.shuffle_sync_bfly(send0, offset=1)
                        received1 = cute.arch.shuffle_sync_bfly(send1, offset=1)
                        value0 = accum_mn[r, column]
                        value1 = accum_mn[r, column + 1]
                        value2 = received0
                        value3 = received1
                        dim = output_coordinates_mn[r, column][1]
                        if odd_lane:
                            value0 = received0
                            value1 = received1
                            value2 = accum_mn[r, column + 2]
                            value3 = accum_mn[r, column + 3]
                            dim = output_coordinates_mn[r, column + 2][1] - 2
                        if beam < q.shape[1]:
                            partial_ptr = partials.iterator + cute.crd2idx(
                                (batch, beam, head, split, dim + 4), partials.layout
                            )
                            llvm.inline_asm(
                                None,
                                [
                                    partial_ptr.toint().ir_value(),
                                    cutlass.Float32(value0).ir_value(),
                                    cutlass.Float32(value1).ir_value(),
                                    cutlass.Float32(value2).ir_value(),
                                    cutlass.Float32(value3).ir_value(),
                                ],
                                "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
                                "l,f,f,f,f,~{memory}",
                                has_side_effects=True,
                                is_align_stack=False,
                                asm_dialect=llvm.AsmDialect.AD_ATT,
                            )

    @cute.jit
    def consume_context_tile(
        self,
        q,
        context_begin,
        context_len,
        beam_begin,
        scale,
        stage_k,
        stage_vt,
        shared_q,
        shared_q_copy,
        smem_copy_q,
        smem_copy_k,
        smem_copy_v,
        tiled_mma_qk,
        tiled_mma_pv,
        fragment_q,
        fragment_k,
        fragment_v,
        fragment_q_copy,
        fragment_k_copy,
        fragment_v_copy,
        scores,
        rP,
        p_mma,
        accum,
        row_max,
        row_sum,
        score_coordinates_mn,
        full_tile: cutlass.Constexpr,
        is_first_tile: cutlass.Constexpr,
    ):
        # This helper is specialized/inlined by CuTe; there is no GPU launch here.
        scores_mn = layout_utils.reshape_acc_to_mn(scores)
        accum_mn = layout_utils.reshape_acc_to_mn(accum)
        num_rows = cute.size(accum_mn, mode=[0])
        num_score_columns = cute.size(scores_mn, mode=[1])
        num_output_columns = cute.size(accum_mn, mode=[1])
        shared_k_copy = smem_copy_k.partition_S(stage_k)
        shared_v_copy = smem_copy_v.partition_S(stage_vt)
        scores.fill(0.0)
        for k in cutlass.range_constexpr(cute.size(shared_q, mode=[2])):
            cute.copy(
                smem_copy_q,
                shared_q_copy[None, None, k],
                fragment_q_copy[None, None, 0],
            )
            cute.copy(
                smem_copy_k,
                shared_k_copy[None, None, k],
                fragment_k_copy[None, None, 0],
            )
            cute.gemm(
                tiled_mma_qk,
                scores,
                fragment_q[None, None, 0],
                fragment_k[None, None, 0],
                scores,
            )

        for r in cutlass.range_constexpr(num_rows):
            if cutlass.const_expr(not full_tile or q.shape[1] % self.tile_m != 0):
                local_beam = score_coordinates_mn[r, 0][0]
                beam = beam_begin + local_beam
            new_max = row_max[r]
            for c in cutlass.range_constexpr(num_score_columns):
                if cutlass.const_expr(full_tile):
                    if cutlass.const_expr(q.shape[1] % self.tile_m == 0):
                        score = scores_mn[r, c] * scale
                    else:
                        score = -cutlass.Float32.inf
                        if beam < q.shape[1]:
                            score = scores_mn[r, c] * scale
                else:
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
            if cutlass.const_expr(not is_first_tile):
                old_weight = cute.math.exp2((row_max[r] - safe_max) * _LOG2_E)
            tile_sum = cutlass.Float32(0.0)
            for c in cutlass.range_constexpr(num_score_columns):
                weight = cute.math.exp2((scores_mn[r, c] - safe_max) * _LOG2_E)
                scores_mn[r, c] = weight
                tile_sum += weight
            # Wide-tile context sums stay lane-private until all tiles finish.
            if cutlass.const_expr(self.tile_m != 128):
                for i in cutlass.range_constexpr(2):
                    tile_sum += cute.arch.shuffle_sync_bfly(tile_sum, offset=1 << i)
            if cutlass.const_expr(is_first_tile):
                # Initial state is max=-inf, sum=0, accumulator=0.
                row_sum[r] = tile_sum
            else:
                row_sum[r] = row_sum[r] * old_weight + tile_sum
            row_max[r] = new_max
            if cutlass.const_expr(not is_first_tile):
                for c in cutlass.range_constexpr(num_output_columns):
                    accum_mn[r, c] = accum_mn[r, c] * old_weight

        rP.store(scores.load().to(cutlass.BFloat16))
        for k in cutlass.range_constexpr(cute.size(p_mma, mode=[2])):
            cute.copy(
                smem_copy_v,
                shared_v_copy[None, None, k],
                fragment_v_copy[None, None, 0],
            )
            cute.gemm(
                tiled_mma_pv,
                accum,
                p_mma[None, None, k],
                fragment_v[None, None, 0],
                accum,
            )

    @cute.jit
    def issue_context_tma(
        self,
        sK: cute.Tensor,
        sV: cute.Tensor,
        context_pages: cute.Tensor,
        batch: cutlass.Int32,
        kv_head: cutlass.Int32,
        context_begin: cutlass.Int32,
        tma_atom_k,
        tma_key,
        tma_atom_v,
        tma_value,
        context_barrier,
    ):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                context_barrier, self.tile_n * self.head_dim * 2 * 2
            )
        for page_in_tile in cutlass.range_constexpr(self.tile_n // 16):
            physical_page = context_pages[batch, context_begin // 16 + page_in_tile]
            for half in cutlass.range_constexpr(self.head_dim // 64):
                src_k = cute.local_tile(
                    tma_key[None, None, kv_head], (16, 64), (physical_page, half)
                )
                src_v = cute.local_tile(
                    tma_value[None, None, kv_head], (16, 64), (physical_page, half)
                )
                dst_k = cute.local_tile(sK, (16, 64), (page_in_tile, half))
                dst_v = cute.local_tile(sV, (16, 64), (page_in_tile, half))
                copy_k, coord_k = cpasync.tma_partition(
                    tma_atom_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(dst_k, 0, 2),
                    cute.group_modes(src_k, 0, 2),
                )
                copy_v, coord_v = cpasync.tma_partition(
                    tma_atom_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(dst_v, 0, 2),
                    cute.group_modes(src_v, 0, 2),
                )
                # The TMA copy atom elects its issuing lane itself.
                cute.copy(tma_atom_k, coord_k, copy_k, tma_bar_ptr=context_barrier)
                cute.copy(tma_atom_v, coord_v, copy_v, tma_bar_ptr=context_barrier)

    @cute.kernel
    def combine(self, partials: cute.Tensor, out: cute.Tensor):
        # One warp merges one beam's unnormalized FP32 attention states.
        beam_tile, head, batch = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        beam = beam_tile * 4 + thread // 32
        lane = thread % 32
        lane_split = lane % self.combine_group_size
        if beam < out.shape[1]:
            split_max = -cutlass.Float32.inf
            split_sum = cutlass.Float32(0.0)
            if lane_split < self.num_splits:
                split_max = partials[batch, beam, head, lane_split, 0]
                split_sum = partials[batch, beam, head, lane_split, 1]
            row_max = split_max
            for i in cutlass.range_constexpr(self.combine_group_bits):
                row_max = cute.arch.fmax(
                    row_max, cute.arch.shuffle_sync_bfly(row_max, offset=1 << i)
                )
            safe_max = row_max
            if row_max == -cutlass.Float32.inf:
                safe_max = cutlass.Float32(0.0)
            weight = cute.math.exp2((split_max - safe_max) * _LOG2_E)
            denominator = weight * split_sum
            for i in cutlass.range_constexpr(self.combine_group_bits):
                denominator += cute.arch.shuffle_sync_bfly(denominator, offset=1 << i)

            numerators = cute.make_rmem_tensor(
                (cute.ceil_div(self.head_dim, 32),), cutlass.Float32
            )
            numerators.fill(0.0)
            for split in cutlass.range_constexpr(self.num_splits):
                split_weight = cute.arch.shuffle_sync(
                    weight,
                    split,
                    mask_and_clamp=((32 - self.combine_group_size) << 8) | 31,
                )
                for i in cutlass.range_constexpr(cute.ceil_div(self.head_dim, 32)):
                    dim = lane + i * 32
                    if dim < self.head_dim:
                        numerators[i] += (
                            split_weight * partials[batch, beam, head, split, dim + 4]
                        )
            inv_sum = cutlass.Float32(0.0)
            if denominator > 0.0:
                inv_sum = cutlass.Float32(1.0) / denominator
            for i in cutlass.range_constexpr(cute.ceil_div(self.head_dim, 32)):
                dim = lane + i * 32
                if dim < self.head_dim:
                    out[batch, beam, head, dim] = cutlass.BFloat16(
                        numerators[i] * inv_sum
                    )
