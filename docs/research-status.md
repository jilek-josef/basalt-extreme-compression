# Research status

## Scope and evaluation contract

The objective is a smaller resident representation of routed experts, with CPU/GPU decoding on demand. The selected codec is deterministic and identical in rule for every expert. Its primary objective is original-weight MSE under a hard stream-byte cap; cosine is diagnostic.

The accounted stream size includes trellis payloads, both entropy-coded maps, compressed scales, framing, and padding. No custom table is used by the selected candidate. Engram and non-routed components retain their native representation.

The current evidence covers experts **12051, 8298, 1001, and 7003**. Each has gate, up, and down matrices of 5,120 × 2,304 values. An independent decoder reconstructed every saved stream and verified the exact scales and reported weight metrics. Four experts do not establish model-wide quality.

## MORAX selection and projection

MORAX is the original-MSE variable-rate PAIR1 research direction with multi-start direct-MSE/downstream refinement and compressed exact scales. **The first full-release target is an exact accounted 2.25-bpw cap**, with the existing 1.76 representation retained for downstream ablations and a separate approximately 1.65-bpw configuration for 128 GB systems. The full-model MSE+cosine ablation was rejected and is not part of this codec. **MORAX-2.25 full-model encoding is now running.** The best measured ten-role configuration reaches **8.9337 seconds per role**, projecting **4.7646 days** at **400 W**, with **46.19% mean GPU utilization**, **22.58 effective CPU cores**, and **53.60 GiB sampled worker RAM**; model-wide I/O and role variation are excluded from that estimate. The production writer also reuses each loaded expert across all three roles. The earlier 1.76 downstream encoder measurement was 9.7525 seconds per role, not a measurement of the final 2.25 path.

## MORAX-2.25 implementation evidence

The accounted matrix cap is **3,317,756 payload bytes + 4 length-table bytes = 3,317,760 bytes**, using the 32/34/36/38/40 alphabet. Each expert is capped at 9,953,280 bytes across its three roles. The evaluator accepts the first feasible bounded candidate when the initial representation is over budget, then improves it without exceeding the cap. Actual stream bytes and the cap are recorded in every native result; an earlier over-budget acceptance path is covered by a dedicated regression test.

The native lean callback reproduces the independent bounded gate exactly: MSE **0.050180667**, cosine **0.974624833**, SHA-256 `ee01827b1d7ac023ee362e1c401be31a88118caba67ae47b09ebaaa619f3c6ef`. A complete one-expert writer pilot independently decoded all three roles and improved every role over its bounded baseline, with **9,953,279 accounted bytes**. The writer checkpoints only fully written experts, validates resume prefixes, preserves non-expert sections with their original hashes, and verifies all output sections before publication plus the final whole-file SHA-256. Evidence: [native lean result](../results/morax-2.25-native-lean-gpu-decode-12051-gate.json) and [pack-pilot verification](../results/morax-2.25-pilot-verification.json).

A production-wrapper issue left the native scorer unused despite passing its compatibility check; the corrected parallel wrapper now invokes it and has a direct call-count regression test. A new CUDA gather/permutation decoder is **32.8× faster than the CPU lookup in the isolated 46,080-tile benchmark**, with identical output bits. In the complete lean gate, decode-table time fell from **2.03s to 0.14s** while the final stream stayed byte-identical. Evidence: [decode benchmark](../results/morax-decode-native-bench.json).

The native compressed-stream reader also reconstructs the complete real MORAX gate and exact FP16 scales bit-for-bit, then executes rows with the 32–40 alphabet. Basalt `vpair_rows_test` passes both its existing alphabet and the MORAX alphabet. Full-engine ingestion remains the remaining decoder-integration step. Evidence: [native reader verification](../results/morax-native-reader-verification.json).

The public focused suite passed **19 downstream/objective tests, 6 native-kernel tests, 5 PAIR1 pack tests, 3 CUDA-decode tests, and 2 pack-writer tests**, in addition to the Basalt row test. No full-model KLD/top-1/PPL, RAM/VRAM, SSD-spill, or inference-speed claim is available for the active MORAX-2.25 encode yet.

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

The rerun exposed a guard bug: weighted baseline error had been compared with unweighted candidate error. The guard now compares unweighted original-weight MSE for both, with a dedicated regression test. The guard regression test passes, and the corrected original-pair rerun reproduces all six downstream stream hashes exactly. A gate/up-only variant improved the original pair by 0.0275% on average, versus 0.0308% for the selected all-role variant.

State selection uses weights only; generated inputs evaluate the resulting streams and do not tune the selection. Evidence: [four-expert independent verification](../results/datafree-downstream-four-experts.json), [corrected original-pair run](../results/datafree-downstream-guarded-v2.json), [expert 1001](../results/datafree-downstream-heldout-1001.json), and [expert 7003](../results/datafree-downstream-heldout-7003.json).

The optional CUDA `state_refiner` hook reproduces the expert-12051 gate candidate exactly: 2,595,324 bytes and SHA-256 `564fc2ba89effd05250740c66734cb45b4d7240b4bca0117784b1a9dda28e908`. A one-byte mismatch was isolated to the zlib representation of identical FP16 scales, with zero differing trellis states or rate selections. Preserving and validating the original scale payload eliminated that container-level difference. The scale-payload round-trip and mismatch-rejection tests pass. See the [integration record](../results/downstream-encoder-integration-cuda.json).

The persistent `NativeRoleEncoder` and worker queue accept guarded downstream streams, preserve baseline scale payloads, and validate unchanged maps, scales, bytes, and original-weight MSE. **Twelve focused downstream tests pass.** Real full-matrix expert-12051 gate encoding reproduced both baseline and downstream references byte-for-byte. The downstream wall time was 22.55s serial versus 17.47s for the baseline control; 4, 8, and 16 block workers took **20.91s, 20.00s, and 20.03s**, respectively, with identical stream hashes. Eight workers was retained.

All six complete gate/up/down roles for experts 1001 and 7003 matched independent reference streams byte-for-byte in the persistent queue runs. The initial six-slot run measured **10.059s/role**, **14.09 effective CPU cores**, and **42.55% mean GPU utilization**. Natural-layout full-search input reduced the real full-gate encode from 20.00s to **19.23s** with identical bytes. Full-search 1,024-thread execution and packed two-tile four-bit backtracking then improved the six-role queue from **60.35s to 58.52s**, reaching **9.7525s/role**, **14.58 effective CPU cores**, and **43.45% mean GPU utilization**. The six-role extrapolation is **5.201 days** for 46,080 roles. Four-tile execution, global codebook lookup in the DP loop, one-tile execution, and 1,024-thread short search were slower and were reverted. See the [persistent validation summary](../results/downstream-persistent-validation-summary.json) and [encoder optimization summary](../results/pair1-encoder-optimization-summary.json).

## Fixed-n28 downstream ablation and stopped partial run

The faster fixed-n28 screen reused the older compact representation and one full/short search per role. Strict and proxy-only refinement were identical on all four experts. Mean role-relative MSE improved from **0.096932737 to 0.096123108**, and synthetic expert-output MSE improved by **0.772645%**. Every role had non-worsening original-weight MSE. See [the screen record](../results/downstream-pair1-screen.json).

The full-model run emitted only the proxy-only stream and recorded whether the original-MSE guard would have rejected it. The first four experts passed state, scale and byte checks and had **zero original-MSE guard rejections in 12 roles**. CPU-dominated weighted selection was the initial bottleneck; parallel cache construction and native inverse workers reduced the pilot from 34.54s to 22.48s while preserving every expert hash. The resumed configuration used four cache threads, eight selection threads, and sixteen inverse threads per role. The chained token evaluation was not reached because the run was stopped to focus on further algorithm research. See the [pilot summary](../results/downstream-proxy-pilot-summary.json) and [optimization evidence](../results/downstream-proxy-optimization-summary.json).

At the earlier **2,320 / 15,360 expert (6,960-role)** snapshot, there were zero original-MSE rejections, zero proxy-fallback baseline restorations, and zero byte failures. Future MORAX `NativeRoleEncoder` runs therefore have an explicit `--downstream-guard-free` mode, requiring `--downstream-proxy-only`. It removes both whole-matrix quality fallbacks and the original-MSE diagnostic while retaining per-tile improving selection and byte/map/scale validation. Fourteen downstream tests and five PAIR1 pack tests passed for that change; the native guard-free test reproduces the expected stream byte-for-byte and proves the original-MSE diagnostic is not called. Evidence: [guard-free selection record](../results/downstream-guard-free-selection.json).

The run was subsequently stopped by request at **7,280 / 15,360 experts (47.3958%)**, preserving the partial pack and resumable checkpoint. Its last completed expert hash was verified and no encoder process remained. Across **21,840 roles**, relative MSE fell from **0.096950753 to 0.096093644** (**0.884066%**), mean-role cosine rose from **0.950292431 to 0.950743320**, and all rejection/fallback/byte-failure counts remained zero. This is a partial weight-quality result, not a finalized model or a full-model KLD measurement; token evaluation never started. Evidence: [stopped-run record](../results/downstream-proxy-stopped-7280.json).

## Variable-rate and weighting-objective expansion

A four-expert, twelve-role screen compared the existing variable-rate baseline, fixed-rate forward/reverse downstream refinement, joint downstream rate allocation, joint original-MSE allocation, and downstream refinement after allocation. Every candidate was independently decoded by the writer; all twelve saved best-stream files also passed external SHA-256 and byte-cap checks. Aggregate relative MSE fell from **0.095353214 to 0.095342431** with best-of-candidate selection (**0.011308%**), while cosine rose from **0.951130826 to 0.951136487**. Total stream bytes fell slightly from **31,143,891 to 31,143,886**. Joint original-MSE allocation alone reached **0.095342531**. This is a small incremental weight-quality gain, not a full-model token-quality result. Evidence: [four-expert joint-rate comparison](../results/downstream-variable-rate-four-experts.json).

On four fixed-n28 gate/up matrices, direct original-MSE selection beat diagonal downstream weighting in every role: aggregate MSE **0.096085484 versus 0.096097329**, and mean-role cosine **0.950745064 versus 0.950738848**. Exact 128-row block Gram weighting further improved its downstream proxy but worsened original MSE to **0.096323219**, so it is rejected for the stated weight-MSE objective. Reverse short-to-full selection also worsened aggregate variable-rate MSE by **0.004508%** and is rejected. Evidence: [identity control](../results/downstream-identity-screen.json), [correlation screen](../results/downstream-correlation-screen.json), and the joint-rate comparison above.

The rate allocator now derives its baseline from the supplied alphabet's center entry rather than hardcoding n=28; an n=36-centered regression test covers the intended MORAX-2.25 alphabet. This is encoder support, not a completed 2.25-bpw model measurement.

### Lean multi-start validation and selection

The full multi-start run preserved every earlier winner and improved three of the first six roles. It was then validated on both held-out experts. Across all four experts and twelve roles, best-of-candidate MSE reached **0.095339144**, versus **0.095353214** for the existing variable-rate baseline (**0.014755% lower**), and mean-role cosine reached **0.951138212**. Total stream bytes decreased from **31,143,891 to 31,143,883**. Every role improved over baseline, including the formerly unchanged expert-7003 gate/up matrices. Against the previous downstream leader, the same energy-weighted comparison improves MSE from **0.095345891 to 0.095339144** (**0.007076%**).

A reduced **lean MORAX-MSE** rule reproduced the full multi-start winner's SHA-256 on **all twelve roles**. The rule compares the baseline, direct-MSE forward, downstream-forward, joint-original-MSE-from-downstream-forward, and direct-MSE-post-refined candidates. The extra baseline and identity allocation starts found no improvement; reverse selection, downstream-weighted allocation, and downstream post-refinement are omitted from the lean path. An independent `--lean-mse` execution produced byte-identical best streams on the first six roles. Its timing overlapped another held-out run and is not a controlled speed benchmark. All twelve saved best streams passed external hash and byte-cap checks. Evidence: [four-expert lean validation](../results/downstream-lean-mse-four-experts.json), [full multi-start screen](../results/downstream-variable-rate-multistart-screen.json), [held-out validation](../results/downstream-variable-rate-multistart-heldout.json), and [independent lean execution](../results/downstream-variable-rate-lean-screen.json).

The next required step is a MORAX-2.25 pilot with this rule and the native variable-rate decoder. No full-model KLD/top-1/PPL, RAM/VRAM, SSD-spill, or inference-speed claim is made for this four-expert candidate.

## Full-model MSE/cosine ablation — completed and rejected

The fixed-n28 experiment selected full or shortened states for every normalized tile using `relative MSE + 1.0 * (1 - cosine)`. All 15,360 experts used the same deterministic weight-only rule, with the cosine weight fixed before token evaluation. Raw scales, rate, Engram, and packed size remained unchanged. The exact global-matrix variant had changed only six of 46,080 tiles on a real gate, motivating the per-tile normalized ablation.

The finalized 341,570,805,712-byte model passed `experts` and `meta` section-hash verification. Its SHA-256 is `ad1a1b0a5e30d38ca697d0f7da6e71f3467fccfec7416deea4de852b23acbfa2`. All 15,360 experts and every gate/up/down role improved original-weight MSE. Mean relative MSE fell **0.753%**, from 0.096950461 to 0.0962203026; mean-role cosine rose from 0.950292604 to 0.950677090.

| Metric, 25,600 rows | MSE-only PAIR1 | MSE+cosine | Matched STQ |
|---|---:|---:|---:|
| KLD | **0.282489** | 0.283721 | **0.200651** |
| Top-1 agreement | **84.2422%** | 84.1992% | **87.0430%** |
| PPL ratio | **1.144545** | 1.155362 | 1.148608 |

The paired cosine-minus-MSE KLD change was **+0.00123185**, with a 95% chunk-bootstrap interval of **[−0.00367844, +0.00602644]**. Top-1 changed by **−0.00042969** as a fraction, with interval **[−0.00363281, +0.00296875]**. These differences are not statistically resolved, but the variant fails the predetermined gate requiring both metrics to improve. PPL ratio also worsened. MSE+cosine is therefore excluded from MORAX. The engine memory snapshot recorded **111.55 GiB RSS**, **29.30 GiB VRAM**, and zero SSD spill. Evidence: [complete summary](../results/pair1-cosine-full-summary.json), [MSE paired comparison](../results/kld-pair1-mse-vs-cosine.json), and [STQ paired comparison](../results/kld-stq-vs-pair1-mse-cosine.json).

A finalization bug read the header from the end of the metadata section; it now rewinds to offset zero before reading and rewriting the header. A regression test reproduces the original failure and verifies both section hashes. Four pack tests pass. Token evaluation uses Basalt's locked Python environment, which supplies the declared `regex` dependency.

The scheduler overlaps full/short GPU searches and next-expert normalization/search with current CPU selection and packing. Ordered worker results preserve the exact expert stream and checkpoint order. On a real expert, serial and overlap streams were byte-identical, with elapsed time reduced from 9.65s to 7.29s (**1.32×**). See the [overlap record](../results/pair1-cosine-overlap-pilot.json), [pipeline record](../results/pair1-cosine-pipeline-pilot.json), and [worker-scaling record](../results/pair1-cosine-worker-scaling.json).

Normalized MSE/cosine selection also runs on CUDA with exact inverse-permutation handling and FP64 reductions. Cached baseline metrics and the native inverse transform reduced measured selection-plus-metric time from 1.358s to 0.142s. Larger 8192-tile batches and table-lookup substitution were slower and were reverted. See the [GPU-scoring pilot](../results/pair1-cosine-gpu-score-pilot.json).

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

The best earlier persistent queue measurement without downstream refinement was **9.184 seconds per role**, or **4.90 days** when extrapolated over 46,080 roles. The initial validated eight-worker downstream configuration measured **10.059 seconds per role**; natural input and kernel improvements reduced this to **9.7525 seconds per role**, or **5.201 days** on the same extrapolation. These are six-role estimates excluding model-wide I/O and role variation. The one-day target requires **1.875 seconds per role** and remains unmet. Six simultaneous workers was the tested safe limit in the earlier configuration; twelve failed a CUDA workspace allocation. No variable-rate full-model encode has started.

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
2. Optimize full/short CUDA search and encoder overlap while preserving exact output guarantees.
3. Integrate the latest compressed-scale VPAIR streams into the native model path, then encode the selected original-MSE rule model-wide.
4. Run paired native-engine KLD/top-1/PPL measurements, record RAM/VRAM and SSD spill, then benchmark end-to-end decode and prefill against matched STQ.
5. Choose the two memory tiers from measured residency and quality; evaluate any further codec improvement by total accounted bytes and original-weight MSE first.
