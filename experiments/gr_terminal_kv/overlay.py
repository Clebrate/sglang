"""Use a current-KV graph only for all-terminal GR batches."""
import importlib
import importlib.util
from pathlib import Path
import sys


TERMINAL_VARIANT = "beam_terminal_current"
_terminal_capture = False


def install(arm):
    if arm == "baseline_776":
        return

    backend = importlib.import_module("sglang.srt.layers.attention.gr_paged_backend")
    beam_runner = importlib.import_module("sglang.srt.beam_search.beam_decode_cuda_graph_runner")
    decode_runner = importlib.import_module("sglang.srt.model_executor.runner.decode_cuda_graph_runner")
    capture_mode = importlib.import_module("sglang.srt.model_executor.runner_utils.capture_mode")
    cls = beam_runner.BeamDecodeCudaGraphRunner
    if getattr(cls, "_terminal_current_installed", False):
        return

    module_name = "gr_terminal_current"
    spec = importlib.util.spec_from_file_location(
        module_name, Path(__file__).resolve().parent / "candidates/current_unified_load.py"
    )
    current = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = current
    spec.loader.exec_module(current)
    native_writer = arm == "terminal_direct_write"
    original_forward = backend.GRPagedAttentionBackend.forward_decode
    original_capture = cls.capture_one_shape
    original_resolve = cls._resolve_lora_variant
    torch = backend.torch

    def forward_decode(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        if not _terminal_capture or k is None or v is None:
            return original_forward(self, q, k, v, layer, batch,
                                    save_kv_cache=save_kv_cache, **kwargs)
        if native_writer:
            self._write_kv(k, v, layer, batch, save_kv_cache)
        key_pool, value_pool = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        meta = self.forward_metadata
        if meta.row_indices is not None:
            q = q.index_select(0, meta.row_indices.reshape(-1))
        query = q.reshape(meta.batch_size, meta.beam_width,
                          layer.tp_q_head_num, layer.head_dim)
        context_pages, beam_pages, ancestor_columns = meta.decode_views
        output = current.gr_paged_decode_attention(
            q=query, key_pool=key_pool, value_pool=value_pool,
            context_pages=context_pages, beam_pages=beam_pages,
            ancestor_columns=ancestor_columns, context_lens=self.context_lens,
            history_lens=self.history_lens, page_size=meta.page_size,
            scale=layer.scaling, _workspace=meta.decode_workspace,
            current_key=k.view(-1, key_pool.shape[1], layer.head_dim),
            current_value=v.view(-1, value_pool.shape[1], layer.head_dim),
            current_row_indices=meta.row_indices,
        )
        output = output.reshape(q.shape[0], -1)
        if meta.row_indices is not None:
            ordered = torch.empty_like(output)
            ordered.index_copy_(0, meta.row_indices.reshape(-1), output)
            output = ordered
        return output

    def capture(self, size, forward, variant_label=None, attention_variant=None):
        global _terminal_capture
        original_capture(self, size, forward, variant_label, attention_variant)
        inputs = self._beam_graph_inputs
        if inputs is None or inputs.gr_paged_input is None or not inputs.can_capture(size):
            return
        self._set_profile_trace_tag(
            size, TERMINAL_VARIANT, attention_variant,
            capture_mode.get_capture_logits_variant(),
        )
        self._capturing_beam_graph = True
        _terminal_capture = True
        try:
            decode_runner.DecodeCudaGraphRunner.capture_one_shape(
                self, size, forward, TERMINAL_VARIANT, attention_variant
            )
        finally:
            _terminal_capture = False
            self._capturing_beam_graph = False
        print(
            f"GR_TERMINAL_GRAPH_CAPTURE rows={size} "
            f"writer={str(native_writer).lower()} variant={TERMINAL_VARIANT}",
            flush=True,
        )

    def resolve(self, forward_batch):
        beam = forward_batch.beam
        metadata = None if beam is None else beam.gr_paged_metadata
        groups = () if metadata is None else getattr(metadata, "groups", ())
        if groups and all(not group.persist_current for group in groups):
            return TERMINAL_VARIANT
        return original_resolve(self, forward_batch)

    backend.GRPagedAttentionBackend.forward_decode = forward_decode
    cls.capture_one_shape = capture
    cls._resolve_lora_variant = resolve
    cls._terminal_current_installed = True
