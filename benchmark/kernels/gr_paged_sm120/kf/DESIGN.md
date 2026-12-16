# Design and ablation notes

## Where the work moved from O5

The starting point is precision-fixed O5, which adds a second BF16 PV contribution for discarded softmax probability residuals. The KF implementation changes the decode schedule and arithmetic strategy together; it is not just a tile-size tweak.

| Source entry | Role |
|---|---|
| `run` | Select 64x64 tiles, bulk/tail groups and split counts from workload metadata and SM count; cache compilation by shape/stride/type and schedule. |
| `Decode.__call__` | Select local V conversion or shared packing, launch attention, merge tail partials and evaluate precision repair. |
| `pack_v`, `issue_v` | Gather/convert V, reuse packed data on larger grids and carry magnitude bounds. |
| `attend`, `add_ancestry` | Pair compatible GQA heads, compute QK/online softmax/PV, and account for private beam-history tokens. |
| `range_for_split`, `merge`, `merge_only` | Split the underfilled tail while leaving bulk groups unsplit; normalize and merge split state, with compressed partials where selected. |
| `precise` and repair work in `merge` | Use signed ranges/scores and error-credit checks to identify rows requiring ordered FP32 recomputation. |

Adaptive PV uses FP16 work and selected FP8 residual correction, with additional half-precision or ordered FP32 work where the guard requests it. Q/K/V model interfaces stay BF16. The guard is part of numerical correctness and must remain active during any performance ablation. Bounds and thresholds are not a universal proof for untested distributions.

## Existing stage breakdown

These are CPU wall-timeline stages from the unprofiled final E2E runs, not GPU-kernel categories. In particular, `decode` includes all decoder layers, vocabulary projection and beam-search work; it must not be called attention time. See [stage-breakdown.csv](stage-breakdown.csv) for every configuration.

| W | C | KF+fusion E2E | Prefill | Decode (two forwards) | Other |
|---:|---:|---:|---:|---:|---:|
|256|1024|26.322|12.400 (47.1%)|12.066 (45.8%)|1.857|
|256|4096|55.655|39.769 (71.5%)|13.173 (23.7%)|2.713|
|2048|1024|89.446|12.578 (14.1%)|71.029 (79.4%)|5.838|
|2048|4096|127.013|40.075 (31.6%)|80.335 (63.2%)|6.603|

Values are milliseconds. Prefill is the largest stage at C4096/W256; decode dominates W2048. This identifies where to inspect GPU work, but does not assign the total stage cost to attention or MLP.

## Ablation order

1. First obtain a GPU-node trace with Graphs still enabled. Separate attention kernels, fused MLP, other GEMMs, beam-search kernels, memory operations and unclassified kernels. Use profiled runs only for mechanism/cost attribution, not as replacements for the unprofiled E2E latency table.
2. Run the 2x2 implementation experiment on one code snapshot: precision-fixed O5 vs KF (`SGLANG_USE_KF_SM120_DECODE=0/1`), each with fusion off/on. Keep model, inputs, graph settings and precision gates identical. The existing Main-vs-KF table does not substitute for this O5/KF ablation.
3. Then isolate KF scheduling mechanisms: GQA head pairing, bulk/tail split selection, local vs prepacked V, partial representation and launch overlap. These are coupled layout/launch choices, so each variant requires implementation changes plus independent numerical and sanitizer checks.
4. Evaluate precision work separately using conservative full-precision paths. Do not disable repair/guards or relax the tolerance to produce a faster but incorrect variant.
5. For every accepted variant report latency by shape, number of launches, bytes moved where measurable, precision-repair incidence when instrumented, and both operator and E2E performance. Do not assign per-optimization speedup contributions without measured variants.
