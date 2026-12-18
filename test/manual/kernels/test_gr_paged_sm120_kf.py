"""GPU regression for the KF/O5 dispatcher, fallback, and CUDA Graph replay.

Run on SM120 using the project's supported Torch/CuTe/QuACK environment:
    python test/manual/kernels/test_gr_paged_sm120_kf.py
"""

import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "requires an SM120 GPU",
)
class TestKFSm120Dispatch(unittest.TestCase):
    def test_dispatch_and_original_precision_gate(self):
        from sglang.kernels.ops.attention import gr_paged_decode_attention_sm120 as api
        from sglang.srt.environ import envs

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        cases = [
            (1024, 256, 128, 1, 1.0, True, False),
            (4096, 256, 128, 2, 1.0, True, False),
            (97, 16, 64, 2, 1.0, False, False),
            (97, 16, 128, 2, 0.75, False, False),
            (97, 16, 128, 2, 1.0, False, True),
        ]
        for context, width, dim, history, scale_factor, eligible, padded_q in cases:
            with self.subTest(
                context=context, width=width, dim=dim, scale=scale_factor
            ):
                generator = torch.Generator(device="cuda").manual_seed(810003 + dim)
                heads, kv_heads, page = 16, 8, 16
                cp, wp = (context + page - 1) // page, (width + page - 1) // page
                nt = (cp + history * wp + 3) * page
                packed = (
                    torch.randn(
                        (1, width, (heads + 2 * kv_heads) * dim + int(padded_q)),
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=generator,
                    )
                    * 0.1
                )
                q = packed[..., : heads * dim].view(1, width, heads, dim)
                pools = (
                    torch.randn(
                        (2, nt, kv_heads, dim),
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=generator,
                    )
                    * 0.1
                )
                key, value = pools[0], pools[1]
                pages = torch.arange(cp + 1, dtype=torch.int64, device="cuda")[None]
                beams = torch.zeros((1, 8, wp + 1), dtype=torch.int64, device="cuda")
                ancestors = torch.zeros(
                    (1, 8, width), dtype=torch.int64, device="cuda"
                ).transpose(1, 2)
                for step in range(history):
                    beams[0, step, :wp] = (
                        torch.arange(wp, device="cuda") + cp + step * wp
                    )
                    ancestors[0, :, step] = torch.arange(width, device="cuda")
                lens = torch.tensor(
                    [context, history], dtype=torch.int32, device="cuda"
                )
                inputs = (q, key, value, pages, beams, ancestors)
                kwargs = dict(
                    context_lens=lens[:1],
                    history_lens=lens[1:],
                    page_size=page,
                    scale=dim**-0.5 * scale_factor,
                )
                positions = torch.arange(context, device="cuda")
                ctx_slots = pages[0, positions // page] * page + positions % page
                columns = torch.arange(width, device="cuda")
                hist_slots = torch.stack(
                    [
                        beams[0, step, columns // page] * page + columns % page
                        for step in range(history)
                    ],
                    dim=1,
                )
                kctx = key[ctx_slots].float().repeat_interleave(2, dim=1)
                vctx = value[ctx_slots].float().repeat_interleave(2, dim=1)
                kh = key[hist_slots].float().repeat_interleave(2, dim=2)
                vh = value[hist_slots].float().repeat_interleave(2, dim=2)
                ctx_scores = torch.einsum("whd,chd->whc", q[0].float(), kctx)
                hist_scores = torch.einsum("whd,wshd->whs", q[0].float(), kh)
                probability = torch.softmax(
                    torch.cat([ctx_scores, hist_scores], dim=-1) * kwargs["scale"],
                    dim=-1,
                )
                gold = (
                    torch.einsum("whc,chd->whd", probability[..., :context], vctx)
                    + torch.einsum("whs,wshd->whd", probability[..., context:], vh)
                )[None]
                with envs.SGLANG_USE_KF_SM120_DECODE.override(False):
                    o5 = api.gr_paged_decode_attention(*inputs, **kwargs)
                with envs.SGLANG_USE_KF_SM120_DECODE.override(True):
                    with patch.object(
                        api, "_run_kf_decode", wraps=api._run_kf_decode
                    ) as tracked:
                        actual = api.gr_paged_decode_attention(*inputs, **kwargs)
                        self.assertEqual(tracked.call_count, int(eligible))
                    if eligible:
                        direct = api._run_kf_decode(*inputs, lens[:1], lens[1:])
                        self.assertTrue(torch.equal(actual, direct))
                    else:
                        self.assertTrue(torch.equal(actual, o5))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graphed = api.gr_paged_decode_attention(*inputs, **kwargs)
                    for _ in range(3):
                        graph.replay()
                        torch.cuda.synchronize()
                        self.assertTrue(torch.equal(actual, graphed))
                for output in [o5, actual, graphed]:
                    self.assertTrue(torch.isfinite(output).all().item())
                    error = (output.float() - gold).abs()
                    self.assertEqual(int((error > 0.002 + 0.008 * gold.abs()).sum()), 0)


if __name__ == "__main__":
    unittest.main()
