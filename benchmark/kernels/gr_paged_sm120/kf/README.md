# SM120 KF decode and SwiGLU fusion

This branch integrates the validated KF decode kernel on top of the precision-fixed O5 implementation, plus the same QuACK gate/up GEMM + SwiGLU fusion as the frozen Main comparison. The precision-fixed O5 code remains in the dispatcher as a fallback and ablation control.

## Controls

Set these before starting a fresh SGLang process and capturing its graphs:

```bash
export SGLANG_USE_KF_SM120_DECODE=1       # default: enable the validated KF path
export SGLANG_USE_QUACK_SWIGLU_GEMM=1     # opt in to Main-equivalent MLP fusion
```

Set either flag to `0` for the corresponding control. The KF dispatcher requires SM120 (selected by the existing GR backend), P16, D128, BF16 Q/K/V with aligned contiguous inner dimensions and 16-byte-aligned outer strides, natural `D**-0.5` scaling, int64 page/ancestry tables and int32 lengths. Other supported input contracts retain the O5 path, including D64 and custom attention scales. The exported KF implementation itself supports additional shapes; the integration deliberately routes only this validated subset.

Fusion is eligible only for supported SM120 BF16 unquantized layers, and retains Main's deterministic-inference and on-policy RL exclusions. Fusion applies SiLU-and-multiply to FP32 GEMM accumulators without intermediate BF16 rounding, so fused and unfused model outputs need not be bitwise equal.

## Implementation

- `python/sglang/kernels/ops/attention/kf_sm120/decode.py`: byte-preserved local compilefix02 of KF candidate `728c8228a0eb217a2acf3e31ab82f6967efa3b2405b95f16ad8676188889db30`. SHA256: `d123a39c3e163474ae0f4a2b28d0743390437d893fe9de05df5a7fd31c4d670e`.
- `gr_paged_decode_attention_sm120.py`: guarded dispatcher and original precision-fixed O5 fallback.
- `dual_gemm.py`, GEMM registry and `quack_swiglu_gemm.py`: Main-equivalent fusion dispatch, registration and implementation.
- See [design and ablation notes](DESIGN.md) for the launch structure and limits of the current breakdown.

The original KF export required a local CuTe compatibility fix: separate the BF16 output and FP32 partial-store pointer variable names from the BF16 Q-load pointer. Arithmetic and launches are unchanged. The vendored kernel is excluded from automatic source rewriting to preserve its tested hash; integration code remains formatted and linted.

## Fixed-input E2E results

Qwen3-1.7B BF16 TP1, B1, concurrency 1, full vocabulary, CUDA Graphs on. Each request generates 3 tokens (one prefill and two decode forwards). Each cell uses three fresh-server rounds with 200 warmups and 300 timed requests per round. The 900 samples repeat the same fixed request set across rounds. Latency includes client JSON encoding, loopback HTTP and response parsing. Main is a frozen content snapshot, not a claim about the latest upstream HEAD.

| W | C | Main split | Main + fusion | KF | KF + fusion |
|---:|---:|---:|---:|---:|---:|
|256|1024|29.112 ms|26.928 ms|28.762 ms|26.322 ms|
|256|4096|61.231 ms|56.727 ms|60.074 ms|55.655 ms|
|2048|1024|96.743 ms|92.633 ms|94.834 ms|89.446 ms|
|2048|4096|137.895 ms|130.776 ms|133.942 ms|127.013 ms|

Full P50/P95 and per-round means are in [e2e-results.csv](e2e-results.csv). All 48 formal runs (14,400 timed requests), 16 smoke runs, Graph counters, source hashes and 28-layer fusion dispatch were checked. These measured runs used the same KF implementation through an isolated adapter; the repository dispatcher adds the documented fallback contract. Its added integration regression is recorded below.

## Numerical and safety validation

- Original attention gate: direct unrounded FP32 reference, `abs(error) <= 0.002 + 0.008 * abs(reference)`, with zero outliers.
- KF source: 44 generated base cases, 64 held-out seeds, 16 additional amplitude stress cases and 672 actual model captures in eager/Graph replay passed. Captures came from reproducible synthetic token requests, not production traffic.
- Additional target geometry probes: 48 generated cases for W2048 and 48 for W256, covering C1024/4096, history 1/2, four distributions and three seeds; baseline and KF passed.
- Attention memcheck/initcheck/synccheck covered eight full actual geometries; racecheck covered nine short-context layout-preserving diagnostic cases. This is scoped evidence, not a proof of memory safety for every input.
- Fusion public API matched frozen Main bitwise in eager/Graph replay, including updated live operands; tested M1/16/256/1024/2048/4096 across the two experiments. Fusion memcheck/synccheck passed on tested shapes.
- Model task accuracy has not been established. Random-token beam overlap/top1/score comparisons are descriptive only; fused/unfused outputs differ.

Run the added dispatcher regression on SM120 with the project GPU environment:

```bash
PYTHONPATH=python python test/manual/kernels/test_gr_paged_sm120_kf.py
```

It checks direct-KF routing, O5-disable control, D64/custom-scale/unaligned-Q-stride fallback, numerical gates and Graph replay. The tested kernel stack was Torch 2.14.1+cu130, CuTe DSL 4.8.0 and CUDA compiler 13.0.48 on RTX PRO 6000 Blackwell Server Edition. Other environments require independent validation.

## Repository integration regression

The added GPU regression covers five routing regimes: natural-scale D128 at C1024/4096 and W256, D64 fallback, custom-scale fallback, and non-16-byte-aligned Q row-stride fallback. It checks the original FP32 numerical gate and three Graph replays. The repository integration also passes a fresh SGLang C1024/W256 Graph smoke with the default KF route and fusion enabled: 28 layers select the fused path, three prefill and six decode Graph forwards, and zero eager forwards. This smoke validates integration, not a replacement E2E performance score.
