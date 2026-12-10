# Ultra-low-VRAM development roadmap

Status: proposed; the experimental local implementation is not yet imported into this fork.

## Objectives and boundaries

- Preserve upstream Boltz-2 weights, complete molecular input and the configured MSA/recycling/sampling settings. Memory scheduling changes must not silently change the scientific experiment.
- Target single-GPU inference on consumer 6 GB cards, with a CPU-RAM budget and explicit fallbacks. Other GPUs, templates, affinity, multiple samples and other molecule types must be tested before advertising support.
- Preserve the original upstream path for regression comparisons and record the precise upstream commit, weights hash, environment and flags.
- Keep research sequences, credentials, weights, full MSA data, large checkpoints and unpublished prediction outputs out of the public Git history.
- Preliminary local feasibility: one 1,845-token complex completed on an RTX 3050 6 GB. A separately generated standard Boltz-2 control showed close structural agreement; MSA and sample settings differed, so this is not numerical equivalence or a controlled speed benchmark.

## Workflow

1. Preserve the actual successful local tree, including untracked helper modules and pre-patch backups. Record the base commit and check it against the fork before reconstruction. Never rewrite upstream history.
2. Reconstruct the verified sequence of changes on an import branch. Use one logical change per commit, with associated tests where possible. Original failure logs and local test results can be summarized without exposing private data. Do not invent historical commits or claim historical tests that were not performed.
3. Review the accumulated changes in a draft baseline PR. Verify that the final imported source matches the successful local source byte-for-byte, or explicitly document intentional differences. Merge with a merge commit or rebase merge to retain the individual commits. Tag the reviewed baseline.
4. Open individual performance issues from the inventory below, after profiling the frozen baseline. Each change has its own branch and PR, with measured results and scientific regression checks. Do not optimise multiple unrelated bottlenecks in one experiment.

## Baseline reconstruction backlog (candidate commit order)

| ID | Logical change | Acceptance criteria |
|---|---|---|
| B01 | Propagate CUDA OOM during development | Failure surfaces with traceback; normal behavior documented |
| B02 | Row-chunk relative positional encoding | Same categorical features and projection; FP32/BF16 tests |
| B03 | Row-chunk contact conditioning | Preserve Fourier features, masking and accumulation |
| B04 | Stream recycling projection | Preserve initial embedding and complete normalized pair representation |
| B05 | Chunk template features | Validate no-template AND real-template paths; masks and geometry |
| B06 | Tile triangle multiplication | Incoming/outgoing, masks, non-divisible sizes; full contraction index |
| B07 | Tile triangle attention | Starting/ending node, full key axis and global bias; masks |
| B08 | Chunk transition residual | Preserve dtype, activation, hidden-channel reduction and residual |
| B09 | Stream template aggregation | Preserve normalization, masks, mean and projection; multiple templates |
| B10 | Stream MSA pair-weighted averaging | Preserve full key axis and head reduction |
| B11 | Chunk MSA transition | Preserve all sequences and residual semantics |
| B12 | Tile outer-product mean | Preserve full MSA reduction and denominator |
| B13 | Stream trunk residual and sequence attention | Preserve full key axis; no truncation |
| B14 | Chunk distogram head and host output | Preserve shape, symmetry, logits and dtype |
| B15 | Stream diffusion pair conditioning and bias | Preserve complete bias and diffusion state |
| B16 | Index atom-pair features | Verify one-hot/padding assumptions; equivalent to dense contraction |
| B17 | Query-chunk diffusion attention | Preserve full keys and multiplicity |
| B18 | Stream confidence initialization | Preserve pair products, distance bins, contacts, bonds and masks |
| B19 | Stage-aware weight residency | Original parameters; correct device placement; explicitly scoped support |
| B20 | CPU confidence heads | Preserve PAE/PDE/pLDDT/pTM/iPTM, including ligand and chain metrics; compare devices |
| B21 | Resumable inference and progress | Atomic checkpoints, identity/RNG checks; actual interrupted CUDA resume and output comparison |

This order is a reconstruction proposal, not a claim that these commits already exist. Actual file dependencies and the historical backup sequence determine the import. Bulk helper code may be introduced incrementally or as an explicitly documented dependency; do not make artificial intermediate states appear production-ready.

## Performance inventory

Observed: triangle multiplication uses 32 x 64 output tiles at N=1845, with roughly 62 tiles/s in one incoming contraction. The implementation uses host FP32 projections and repeatedly uploads the column operand. Previous whole-GPU telemetry showed sustained utilization and substantial host-to-device traffic, but does not attribute bytes or time to individual operators. All other rankings below are hypotheses until measured.

| Area | Candidate cost | Measurement | Candidate remedy (after measurement) |
|---|---|---|---|
| Triangle multiplication | Repeated operand copies, small GEMMs, layout, projection and residual kernels | H2D/D2H bytes, CUDA events, GEMM shapes, tile times, peak memory | Sweep tile shapes; reuse operands; layout-aware batching; bounded pinned staging; overlap transfers; compatible fused kernel |
| Triangle attention | Many anchor/query calls, repeated K/V projection, bias preparation and logits | Call counts, attention kernel times, peak workspace, starting vs ending | Increase anchor/query blocks; cache K/V within anchor; exact memory-efficient attention with full bias and masks |
| MSA pair-weighted averaging | Repeated host weight transfers across sequence blocks, head loops | Bytes, head/sequence/query times | Reorder loops with immutable snapshots, cache feasible blocks, batch heads |
| MSA outer-product mean | Repeated projected operand copies, channel-chunk contractions and denominator | Tile timings, transfer bytes, kernel count | Reuse operands, larger tiles, efficient denominator, preserve full MSA sum |
| MSA transitions and pair transitions | Tiny MLPs, normalization, repeated casts | CUDA timings and allocation profile | Larger adaptive chunks; inference-only fusion with numerical checks |
| Relative position/contact/template/recycling | Repeated projections and feature construction, host round trips | Per-pass times and peak workspace | Reuse only invariant features where lifecycle permits; avoid redundant casts and copies |
| Sequence attention and distogram | Query chunks, pair projection, output materialization | Kernel and output transfer times | Adaptive blocks, compatible exact attention, streaming output |
| Diffusion conditioning and sampling | Pair-bias upload for many layers/steps, repeated projections, atom gathers | Separate conditioning/step timing, per-layer traffic, GPU peaks | Cache immutable bias/keys where valid; scheduling and prefetch; exact indexed kernels |
| Confidence | Pairformer, distance bins, CPU heads, host conversions | Separate pairformer/head and CPU thread timings, RAM/VRAM | Reuse trunk improvements; bounded streaming GPU heads or tuned CPU path |
| Model residency/allocator | Module transfers, synchronization, cache clearing, fragmentation | Stage-transition timings; allocated/reserved/free memory | Keep useful modules resident within budget; reuse buffers; avoid unnecessary synchronization |
| Checkpoint and output I/O | GPU copies, hashing, serialization, fsync, disk writes | Checkpoint sizes, copy/write time, total disk throughput | Tune cadence; avoid redundant invariant writes; safe asynchronous staging only after correctness tests |
| Preprocessing and MSA retrieval | CPU feature construction, disk and network | Separate cold/warm runs | Cache/reuse exact processed inputs; report separately from inference |

## Measurement before optimisation

- Capture a reproducible manifest: commit, dependency versions, CUDA/driver, GPU and host RAM, PCIe link, checkpoint hash, input/MSA hash, flags and RNG seed. Keep private data local.
- Record wall times for preprocessing, template, MSA, each recycle, each Pairformer operator, diffusion conditioning, sampling, confidence, checkpoints and output. Use CUDA events for GPU intervals and monotonic wall time for host work. Synchronize at controlled measurement boundaries, not every production tile.
- Record peak allocated/reserved GPU memory, actual device free memory (including non-PyTorch users), host RSS, swap, copy volume and checkpoint I/O. Use short profiler captures instead of tracing hours of inference.
- Use small synthetic operator fixtures, representative shapes and saved intermediate states for isolated benchmarks. Profile the full frozen baseline with normal checkpoint settings; measure checkpoint overhead separately. Compare the same hardware, input, dtype, seed, weights and MSA settings.
- Rank by fraction of total runtime, feasible speedup, memory cost, numerical risk and complexity. Do not claim a bottleneck solely from high GPU utilization or a Python stack snapshot.
- Initial experiments: triangle tile sweep and measured transfer reuse, then triangle attention and MSA/diffusion experiments ranked by the collected timings. Pin only bounded staging buffers; enforce synchronization and memory limits before enabling asynchronous copies.

## Definition of done

Every PR documents the cause, changed tensor shapes/dtypes/devices, memory complexity, test command, reference implementation, numerical tolerances, speed and peak memory results (or explicitly unmeasured results), and limitations. Tests should include odd lengths, padding, masks, FP32 and BF16 autocast where applicable, and relevant batch/multiplicity paths. Check the original upstream path too.

Full-model validation must include identical processed features, seed, checkpoint and configuration where possible, multiple independent seeds, protein and ligand comparisons after symmetry-aware chain assignment, confidence matrix comparisons, real templates, and additional complexes. Demonstrate actual CUDA checkpoint restart; CPU round-trip tests alone are insufficient. Compare structural variation against repeat runs on the same reference implementation. A preliminary success on one complex is not proof of general equivalence.

No deliberate quantization, reduced MSA, fewer recycles, shorter inputs, fewer sampling steps, sparse interactions or approximate softmax in the default scientific-equivalence path. Any optional approximate mode requires a separate proposal and explicit opt-in.
