# Research status

## Scope and evaluation contract

The objective is a smaller resident representation of routed experts, with CPU/GPU decoding on demand. The selected codec is deterministic and identical in rule for every expert. Its primary objective is original-weight MSE under a hard stream-byte cap; cosine is diagnostic.

The accounted stream size includes trellis payloads, both entropy-coded maps, compressed scales, framing, and padding. No custom table is used by the selected candidate. Engram and non-routed components retain their native representation.

The current evidence covers experts **12051, 8298, 1001, and 7003**. Each has gate, up, and down matrices of 5,120 × 2,304 values. An independent decoder reconstructed every saved stream and verified the exact scales and reported weight metrics. Four experts do not establish model-wide quality.

## Base codec: fixed PAIR1 with compressed scales

1. Apply signed row/column normalization and Hadamard transforms. Preserve the resulting row and column scales as exact FP16 values.
2. Divide normalized matrices into 16 × 16 tiles. A fixed two-weight trellis table determines the reconstruction.
3. Search full and shortened encodings at 24, 26, 28, 30, and 32 words per tile. Optimize the rate/representation allocation against original-weight reconstruction error and an exact byte cap.
4. Encode the rate map and representation map with static rANS, pack trellis states, and compress the scales losslessly with zlib. A four-byte scale-length field is charged.

The scale step improves the complete-expert candidate over raw combined encoding by:

| Expert | MSE reduction | Byte change |
|---|---:|---:|
| 12051 | 0.41785% | −5 |
| 8298 | 0.40617% | −4 |
| 1001 | 0.39971% | −8 |
| 7003 | 0.42312% | −10 |

Detailed metrics: [original pair](../results/alternative-codec-v2-fixed-complete-summary.json), [fresh pair](../results/sparse-residual-v2-scale-summary.json).

## Full-model evidence and its limits

The compact PAIR1 and STQ comparison used **25,600 rows** for both variants. Bootstrap confidence intervals are in the linked result. STQ has lower KLD and higher top-token agreement; compact PAIR1 has a slightly lower PPL ratio. Their speed results have different benchmark and fixed-placement conditions, so the table is descriptive rather than a speed ranking. Both had zero SSD spill in the 120 GiB test.

| Metric | Compact PAIR1 | Matched STQ |
|---|---:|---:|
| KLD | 0.282489 | **0.200651** |
| Top-1 agreement | 84.242% | **87.043%** |
| PPL ratio | **1.144545** | 1.148608 |
| Decode / prefill / overall, tok/s | 71.7 / 198.6 / 74.3 | 69.4 / 171.1 / 73.7 |

The primary PAIR1 result at 2.385069 effective bpw also covers 25,600 rows: KLD 0.110962, top-1 agreement 90.367%, and PPL ratio 1.027275. Its memory run spilled 920 experts / 9.0 GiB under the requested reserve, so it does not meet the target tier.

Evidence: [compact comparison](../results/compact-codec-comparison.json), [paired quality comparison](../results/kld-stq-1.75-vs-pair1-compact.json), [higher-rate PAIR1 quality](../results/kld-pair1-2.375-full-score.json). These results belong to the older full-model packs. The new four-expert leader has no full-model measurements yet.

The two requested tiers remain open: a 192 GB RAM + 32 GB VRAM system with a 20 GB RAM reserve, and a 128 GB RAM system with part of the model resident in VRAM. A roughly 1.65-bpw expert target is a sizing hypothesis for the latter, not a verified model configuration.

## What was tried

| Direction | Measured outcome |
|---|---|
| zfp transform compression | Approximately 12.3× PAIR1 error in the weight screen. |
| HIGGS-like p=3, n=32 grid | Approximately 61% higher MSE than full PAIR1 in the tested configuration. |
| LLVQ shell 8 | 15.2–15.6% higher MSE at 1.75694 bpw. |
| LLVQ shell 9 + rANS | Worse than the leader and above budget; rANS expanded by 1.25–1.29 bits/block. |
| ECASQ, bounded stochastic quantization | Best feasible bounded result was about 4.1× PAIR1 error. |
| Higher-rate entropy trellises | Best sub-cap candidates were about 0.19–0.29 relative MSE. Candidates beating the leader cost at least 1.925516 bpw. |
| Learned/custom trellis tables | Lost to fixed tables with lossless scale compression after complete accounting. |
| Expanded rates and joint block allocation | No complete-matrix improvement at the target byte cap. An expanded-rate candidate with the same total bytes had worse independently decoded MSE. |
| E8/lattice-style VQ, residual VQ, DCT, autoencoders | Explored in `research/`; did not displace the selected fixed-table result under the complete-byte constraint. |
| Identity and diagonal output weighting | Small regressions in synthetic output MSE. |
| Down-projection-derived weighting | Helped only 0.011% and 0.050% in the bounded synthetic test. |
| Synthetic activation coordinate selection | Improved its training objective by 12.6–19.1%, but regressed on every held-out projection and both full-expert forwards. |

The activation experiment uses generated Gaussian inputs, never measured activations or real text. It is explicitly a synthetic ablation, separate from the weight-only production candidate.

### Downstream refinement update

The complete guarded experiment has now been rerun on all four experts. For each gate/up output channel, the proxy uses the corresponding down-projection input-column mean-square, normalized to unit mean with a 0.1 floor. Down uses the original-weight objective. This is a linearized weight-derived proxy, not a measured-activation Hessian.

| Expert | Synthetic output MSE change | Weight MSE, fixed PAIR1 → downstream |
|---|---:|---:|
| 12051 | −0.011237% | 0.095331829 → 0.095326632 |
| 8298 | −0.050283% | 0.095353909 → 0.095346749 |
| 1001 | −0.106874% | 0.095326003 → 0.095310270 |
| 7003 | −0.025355% | 0.095400397 → 0.095399955 |
| **Mean** | **−0.048437%** | **0.095353035 → 0.095345901** |

Mean-role cosine improves from 0.951130826 to **0.951134675**. All twelve independently decoded streams have identical rate maps, representation maps, exact scales, and byte counts relative to their fixed PAIR1 baselines. Original-weight MSE is non-worsening in every role; expert 7003 gate/up correctly retain their baseline streams. Output cosine improves on every expert. The mean output MSE reduction is 0.048437% over generated evaluation inputs; no model-wide KLD result exists yet.

The rerun exposed a guard bug: weighted baseline error had been compared with unweighted candidate error. The guard now compares unweighted original-weight MSE for both, with a dedicated regression test. Nine focused tests pass, and the corrected original-pair rerun reproduces all six downstream stream hashes exactly. A gate/up-only variant improved the original pair by 0.0275% on average, versus 0.0308% for the selected all-role variant.

State selection uses weights only; generated inputs evaluate the resulting streams and do not tune the selection. Evidence: [four-expert independent verification](../results/datafree-downstream-four-experts.json), [corrected original-pair run](../results/datafree-downstream-guarded-v2.json), [expert 1001](../results/datafree-downstream-heldout-1001.json), and [expert 7003](../results/datafree-downstream-heldout-7003.json).

The optional CUDA `state_refiner` hook reproduces the expert-12051 gate candidate exactly: 2,595,324 bytes and SHA-256 `564fc2ba89effd05250740c66734cb45b4d7240b4bca0117784b1a9dda28e908`. A one-byte mismatch was isolated to the zlib representation of identical FP16 scales, with zero differing trellis states or rate selections. Preserving and validating the original scale payload eliminated that container-level difference. The scale-payload round-trip and mismatch-rejection tests pass. See the [integration record](../results/downstream-encoder-integration-cuda.json).

The persistent `NativeRoleEncoder` and worker queue now accept guarded downstream streams, preserve baseline scale payloads, and validate unchanged maps, scales, bytes, and original-weight MSE. Ten focused downstream tests pass, including a mocked persistent-encoder control path. Full-matrix persistent-mode validation and its incremental encoding cost remain pending.

## Full-model MSE/cosine ablation

A separate full-model comparison uses fixed-n28 PAIR1 and the existing complete compact MSE-oriented model as its baseline. For each normalized tile, it selects full or shortened trellis states by `relative MSE + 1.0 * (1 - cosine)`. All experts use the same deterministic weight-only rule; no KLD or text result is used to choose the weight or states. Raw scales, rate, Engram, and packed size remain unchanged.

The exact global-matrix version changed only six of 46,080 tiles relative to MSE-only on a real gate, so the full-model ablation uses the per-tile normalized objective instead. Four selector tests pass. The first two complete pilot experts improved both MSE and cosine:

| Expert | Baseline MSE → candidate MSE | Baseline cosine → candidate cosine |
|---|---:|---:|
| 0 | 0.096919033 → 0.096194421 | 0.950306679 → 0.950688188 |
| 1 | 0.096926694 → 0.096188065 | 0.950302234 → 0.950690703 |

The resumable copy-on-write encoder checks every baseline expert's states and scales before changing only its packed trellis payload. The first five experts passed these checks. A complete run with two pipelined CUDA workers is in progress, followed automatically by a 25,600-row native KLD/top-1/PPL comparison against the existing MSE-only PAIR1 model and matched STQ. Full-model results are pending.

The scheduler overlaps full/short GPU searches and next-expert normalization/search with current CPU selection and packing. Ordered worker results preserve the exact expert stream and checkpoint order. On a real expert, the serial and overlap streams were byte-identical, with elapsed time reduced from 9.65s to 7.29s (**1.32×**). Synthetic byte-equivalence and ordered multi-worker delivery tests pass. The first 16-expert batches, including startup, took 5.09s/expert with four workers and 3.62s/expert with two workers; two workers were retained for the full run. See the [overlap record](../results/pair1-cosine-overlap-pilot.json), [pipeline record](../results/pair1-cosine-pipeline-pilot.json), and [worker-scaling record](../results/pair1-cosine-worker-scaling.json).

Normalized MSE/cosine selection is also implemented in CUDA with exact inverse-permutation handling and FP64 reductions. The real-gate selected states, reconstructed tiles, public weights, and normalized objective match the CPU implementation. Cached baseline metrics and the native inverse transform reduce the measured selection-plus-metric time from 1.358s to 0.142s. Two focused CUDA-scorer tests pass. Larger 8192-tile batches and replacing inline codebook arithmetic with table lookups were both slower in the eight-expert comparison and were reverted. See the [GPU-scoring pilot](../results/pair1-cosine-gpu-score-pilot.json).

Academic starting points for future work include HIGGS, QTIP, TurboQuant, ECASQ, entropy-constrained vector quantization, and universal neural-network compression. The experiments here borrow their mathematical ideas without importing activation-aware outer optimization. This comparison is empirical on selected matrices, not a proof of rate-distortion optimality.

## Native decoder

`basalt/` adds an additive `VPAIR001` container reader and `stq_rows_variable` engine path. Scalar and AVX2 implementations preserve the existing accumulation order, exact FP16 scales, and native single-rate paths.

Verification completed on the working source:

- All 12 four-expert streams, 21 constant rates, five randomized mixed-rate seeds, and malformed-input checks.
- `vpair_rows_test` and `stq_pair1_parity` passed; AddressSanitizer validation passed.
- On a 5,120 × 2,304 matrix with two tokens, exact variable-rate AVX2 decoding took **1.533 ms/call**, versus **30.628 ms** scalar in the same ABBA session: **19.978×**. Workspace: 3,436,060 bytes.
- Existing single-rate controls were 1.264 ms for AVX2 and 0.796 ms for AVX-512.

The microbenchmark was on an AMD Ryzen 9 9950X3D with dynamic CPU frequency; full timings and controls are in [the benchmark record](../results/native-variable-rows-benchmark.json). These are row-kernel measurements, not model-wide throughput or a GPU decoder benchmark.

Relevant implementation files: `basalt/src/kernels/cpu/vpair_reader.cpp`, `stq_pair_cpu.cpp`, `stq_pair_avx2.cpp`, `basalt/include/basalt/kernels/cpu/exl3_cpu.hpp`, and `basalt/tests/kernels/vpair_rows_test.cpp`.

## Encoding throughput and parity

The best persistent encoder queue measurement was **9.184 seconds per role**. Extrapolating six measured roles to all 46,080 roles gives **4.90 days**, excluding model-wide I/O and role variation. The one-day target needs **1.875 seconds per role**, a further **4.90×** improvement. Six simultaneous workers was the tested safe limit in this configuration; twelve failed a CUDA workspace allocation. No full-model encode has started.

The optimized encoder/reference discrepancy has been traced to **NumPy/BLAS-backend-dependent FP64 rounding affecting two rate-allocation decisions**, not a codec change:

- System NumPy 2.5.5 reproduces reference SHA-256 `e6db84e71734f3092b029dbdf4760c2e64ec75ed22debb358f88dad43ea6fb06`: 2,595,322 bytes and relative MSE 0.0952437192357.
- Venv NumPy 2.5.3 with scipy-openblas produces `14e50535891bb98147ffb2e1cc5a14fc6cce8d79dc6440a35ae788ab1843af09`: 2,595,323 bytes and relative MSE 0.0952423415020.
- Tile 23311 changes from rate 28 to 30; tile 37603 changes from 24 to 30. There are 364 changed packed-state words; representation flags and exact scales are identical.
- Both streams are valid for the same algorithm and fit the cap. The candidate reduces relative MSE by 0.0014465%, so cross-environment bit identity is not guaranteed. The original reference remains the leader for the published measurements.
- Full-start scoring and disabling `unchanged_deltas` preserve the candidate hash. The overlapped system-Python pipeline retains all 24 reference hashes, ruling out CUDA overlap as the cause. The initial-start score comparison found zero differences under system NumPy.

Evidence: [source-semantics audit](../results/source-semantics-audit.json). The focused audit passed three tests under system Python; its cross-environment subset passed nine tests, skipped one backend-specific test, and passed 130 subtests. The binary-stream comparison skips when the private reference fixtures are unavailable.

The earlier working-source suite reported **177 passed, 1 skipped, and 175 subtests passed**. The full-model encoder still waits for a practical throughput target and a pinned numerical environment for reproducible allocation.

## Next decision points

1. Pin the numerical backend and record the resulting stream hashes for full-model reproduction.
2. Validate the persistent downstream mode on full matrices and measure its incremental encoding cost.
3. Reach a practical full-model encoding time while preserving exact output guarantees.
4. Encode and validate the selected rule model-wide.
5. Run paired native-engine KLD/top-1/PPL measurements, record RAM/VRAM and SSD spill, then benchmark end-to-end decode and prefill against matched STQ.
6. Choose the two memory tiers from measured residency and quality; evaluate any further codec improvement by total accounted bytes and original-weight MSE first.
