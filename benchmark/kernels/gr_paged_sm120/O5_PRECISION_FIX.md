# SM120 paged decode: preserve context probability precision

The O5 implementation converts FP32 online-softmax context weights to BF16 before PV while accumulating the denominator from the FP32 weights. On captured Qwen3-1.7B decode activations this exceeds the required elementwise error tolerance.

Keep the BF16 Tensor Core path and add a second PV contribution using `BF16(P - FP32(BF16(P)))`. QK, history, split scheduling, normalization and BF16 output are unchanged. This compensates the discarded probability residual; it does not make intermediate probabilities lossless FP32.

## Validation

- GPU: NVIDIA RTX PRO 6000 Blackwell (SM120); CuTe DSL 4.8, PyTorch 2.14.1+cu130.
- Real-input geometry: B1/C1024/W2048/Q16/KV8/D128/P16, BF16, history 1 and 2. All 28 layers from each of three reproducible requests (seeds 42, 200, 201): 168 snapshots. Inputs were captured from the previously deployed O6 trajectory, then held identical for comparison; this is an operator replay, not an O5 model-quality evaluation.
- Restore packed Q strides, K/V shared storage offsets, physical pages, ancestry and lengths. Compare all 704,643,072 output elements per implementation against a direct FP32 oracle with TF32 disabled. Require zero violations of `abs(error) <= 0.002 + 0.008 * abs(reference)`.
- Original O5: 104/168 snapshots fail; 413,645 violating elements in both eager and CUDA Graph execution.
- This change: zero violating elements in eager and CUDA Graph execution; all outputs finite.
- Additional project-harness regression: 12 synthetic cases x 3 seeds; 36 eager executions and 180 Graph replays pass. Includes other target C/W combinations, ragged pages, D64 GQA, MHA and mixed-batch history. These additional cases use random inputs, not captured activations.

## Performance and remaining validation

For the real-input pilot above, median graph operator time across snapshots was 124.26 us for original O5 and 146.48 us with compensation. Geometric mean of per-snapshot time ratios is 1.1825 (about 18.3% extra time). Each snapshot uses five warmups and three rounds of 20 replays. Original and fixed variants were measured in separate passes. These are exploratory operator measurements, not end-to-end latency or final campaign baseline values.

This branch starts from O5 commit `8eb520b71890a0e44684264505a944d4f1e7c542`. Other real C/W activations, full-model quality/performance, and sanitizer validation of this revision remain to be completed.
