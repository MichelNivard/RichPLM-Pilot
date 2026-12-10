# A two-arm test of native structural supervision

**Question.** At the same AA training exposure, does teaching a sequence encoder local structural states and long-range geometry improve the geometry recoverable from a single sequence? The baseline is a conventional masked protein language model trained from scratch. Both encoders start with the same weights and train on the same ordered sequences, crops, AA masks and token-indexed learning-rate schedule. Both carry the same heads. Each active loss updates the shared encoder from the first optimizer step.

## What changes between the two runs

| Component | Sequence MLM | Joint model |
|---|---|---|
| Input, including inference | AA IDs and padding mask | Identical |
| Masked-AA loss | 15% selected, 80/10/10 mask/random/keep | Identical |
| 3Di target | — | Cross-entropy over 20 states at every labeled residue in the crop |
| Pair geometry | — | Global and long-range (sequence separation ≥24) Cα distance losses from one symmetric head with 128-dimensional projections |
| Encoder | 16 pre-norm layers, width 768, 12 heads, FFN 3,072, 512-position maximum | Identical |
| Default weighting | AA × 1 | ¼ masked AA + ¼ dense 3Di + ¼ global distance + ¼ long-range distance |

3Di describes the tertiary environment of one residue. Two residues with similar local states can still be far apart. The pair objective asks where sequence-distant residues sit relative to one another. We never feed a ground-truth 3Di token into the encoder, even at unmasked residues. This avoids revealing a masked amino acid through an aligned structural input. A single forward pass on corrupted AA inputs serves all objectives. The native AA remains available at most positions. The held-out 3Di analysis includes a training-fitted lookup that predicts the modal state for each AA, to quantify the contribution of residue identity alone.

The pack stores three centered float16 Cα coordinates per residue. For each crop with at least two finite, confident coordinates (pLDDT ≥70), the joint arm reconstructs distances in the minibatch and supervises **every unordered pair** of those residues. This includes adjacent residues and sequence-distant pairs. For $m$ confident residues there are $m(m-1)/2$ labels. Each target is $\log(1+\min(d,64))$, with the Cα distance $d$ measured in Å. A second reduction takes only pairs at sequence separation ≥24. Both reductions use the same predicted scores, targets and squared errors. Each term averages within a protein and then across proteins with usable pairs for that term. A protein with only short-range labels contributes to the global mean. If a batch has no labels for a distance term, its contribution is zero and the four coefficients stay fixed. This keeps a longer chain from receiving quadratic weight solely because it contains more pairs. A crop without usable coordinates still contributes its AA and 3Di losses.

The distance head projects each residue embedding to two vectors of width 128, averages the two endpoint orderings and adds a learned sequence-separation bias. This parameterization can score a complete map. Its width places no limit on how many pairs receive supervision. Batched matrix multiplication constructs scores without a pair-by-128 feature tensor. The score and target matrices require memory proportional to the squared crop length. These matrices exist only during the batch, and the 512-residue cap bounds their size.

For a cheaper approximation, `--distance-mode sampled` draws 256 unordered pair proposals uniformly with replacement per crop and filters for confidence. The global term uses every eligible proposal and the long-range term uses the eligible proposals at separation ≥24. This reduces pair-head computation and introduces sampling variance. The wall-time difference needs to be measured with the final pack on the H100. Probe fitting follows the same evaluation protocol for both frozen encoders. Each fresh distance probe fits the global distance error over all eligible pairs, and the primary contact test ranks only pairs separated by ≥24 residues. AlphaFold confidence filtering is residue-level and does not resolve uncertain inter-domain orientation.

## Which source to use

| Source | Available supervision | Role in this experiment |
|---|---|---|
| ProstT5 paired release | 17,070,828 train rows, 474 validation and 474 test. AA and observed Foldseek 3Di token IDs aligned by position. Upstream sequence and structure clustering, with whole clusters assigned to splits. | Primary sample. The release fits both candidate ceilings. The two Parquet tracks lack accessions and coordinates. |
| Matching ProstT5 Foldcomp deposit | 63.8 GB compressed archive covering train, validation and test structures | Primary geometry source. A bounded local scan and full-sequence hash join replace millions of API calls. |
| SaProt AF2_UniRef50 | Roughly 40M training proteins in the authors' description. Structure-aware vocabulary derived from AlphaFold structures | Alternative if UniProt identifiers or different coverage matter. Separate the alternating AA/structure fields, handle masked states and supply coordinates for pairs. The minimum design already fits in ProstT5. |
| Foldseek AFDB50 | Prebuilt structural database. Archive listing gives about 114 GiB compressed | Attractive if it is already staged. AA, 3Di and Cα records can share a numeric key. Verify encoding, release, split membership and confidence availability before switching. |
| AFDB-1.6M / AFDB-24M | 1.68M representatives or ~24M structures, with structural cluster IDs and mmCIF. The larger mirror estimates ~1.2 TB | Useful for a new coordinate-rich cohort or independent holdout. More download and token extraction work. |
| TEDBench AFDB | ~750k aligned backbones with per-residue confidence | Smaller candidate for geometry transfer. Screen overlap with pretraining families before interpreting a transfer result. |

[ProstT5 data and split construction](https://huggingface.co/datasets/Rostlab/ProstT5Dataset) · [ProstT5 paper](https://doi.org/10.1093/nargab/lqae150) · [Foldcomp deposit](https://zenodo.org/records/14361626) · [SaProt](https://github.com/westlake-repl/SaProt) · [Foldseek database sizes](https://opendata.mmseqs.org/foldseek/) · [AFDB-1.6M](https://huggingface.co/datasets/timodonnell/afdb-1.6M) · [AFDB-24M](https://huggingface.co/datasets/timodonnell/afdb-24M) · [TEDBench](https://huggingface.co/datasets/TEDBench/afdb)

## Local preparation and quality control

1. Download Parquet shards from one immutable release and verify the LFS digests. Draw training rows uniformly without replacement, using a fixed seed. Reserve all published holdouts before sampling train. The 5M or 15M cap includes holdouts. Reject noncanonical tracks and short chains, claim each full AA sequence once, and report actual counts. The held-out splits have priority for exact duplicates.
2. Keep one deterministic contiguous 512-residue crop for longer chains. The full-chain hash is computed first, and the same offset crops all tracks. This limits both compute and the range of structural claims to the retained window. The same protein has the same crop in every arm and every epoch.
3. For geometry, read native Foldcomp indexes once. By default, try all source records in each split. An optional training fraction selects records by stable hash before decoding. Read the AA identity from compressed backbone bytes, query an on-disk index of the selected cohort, and decode only exact full-chain matches within the designated split. Verify identity again after decoding. Discard ambiguous chains and crops with fewer than two confident Cα positions. Report matched proteins divided by all retained proteins separately for each split. Inspect the tallies for unmatched, rejected and matched chains. This route needs NumPy, PyArrow, Foldcomp and SQLite on CPU.
4. Save variable-length AA and 3Di arrays (2 bytes per retained residue combined) plus offsets. Store only matched Cα tracks (6 extra bytes per structured residue) plus an 8-byte pointer per protein. At mean retained length 220, 5M examples cost about 2.2 GB for both residue tracks and about 6.6 GB for geometry at complete coverage. At 15M these become 6.6 and 19.8 GB. These are decimal GB and actual geometry storage scales with matched residues. Add indexes, manifests, the local identity database and scratch for the resumable join. A full dense float32 map at length 220 alone would use ~194 kB per protein.
5. The public release assigned clusters before splitting. Exact-sequence deduplication adds a second check. For a new external benchmark, screen test proteins and close homologues against the *actual* training cohort, remove overlaps and report coverage. Predicted structure labels share an AlphaFold teacher across these splits.

## Spending 1,000 H100-hours

| Use | Ceiling | Decision |
|---|---:|---|
| MLM baseline | 400 h | One whole pass over the shared training split |
| Joint model | 400 h | Identical data and initialization |
| Calibration and sizing | 20 h | Test 1, 2 and 4 H100s per arm on a shared sample and divide the same 20 GPU-hours among those jobs. |
| Evaluation | 120 h | Held-out masked AA and shared frozen probes first, external experimental transfer next |
| Recovery or confirmatory work | 60 h | Cover interruptions or a matched short-seed replication following the primary result |
| **Total** | **1,000 h** | These are spending ceilings. Surplus can stay unspent. |

At mean retained length 220, one full 5M pass is approximately 1.10B real residues **per arm**. A 15M pass is approximately 3.30B. These estimates include negligible rounding for held-out rows. The planner uses actual training residue counts. With 400 h and 10% headroom the slower arm needs ~849 residues/s for one 5M pass, or ~2,547 residues/s for one 15M pass. Three passes at 5M cost about the same token exposure as one pass at 15M. They test different scientific questions about diversity and repeat exposure.

| Illustrative slower-arm rate | Usable tokens per arm after headroom | Implication |
|---:|---:|---|
| 1,000 residues/s | 1.296B | Approximately 5.9M distinct training proteins |
| 2,000 residues/s | 2.592B | Approximately 11.8M distinct training proteins |
| 2,550 residues/s | 3.305B | Approximately 15M before screening and the staging ceiling |

**Decision rule.** Prepare a candidate token pool across the source shards and exclude external test proteins and close sequence matches. Calibrate on a seeded random sample of 100,000 eligible proteins. For each GPU count compute the single-pass budget using the slower aggregate rate, 10% headroom, 400 GPU-hours per arm and any calendar cap with per-segment queue delays. Choose the most proteins, breaking ties on projected elapsed calendar time. Walk the same seeded ordering and freeze the longest prefix with total cropped residues at or below that budget. Both arms use that manifest once. Compare the projected hours against the actual Slurm accounting when reporting results.

**Evidence for a larger allocation.** Compare validation masked-AA loss on identical held-out positions at matched cumulative training residues. Record initialization, 1%, 2%, and 5% increments through the final complete pass. Use the paired protein bootstrap for pointwise intervals on the difference. Present the final external transfer scores alongside these curves and the actual training GPU-hours from Slurm. Equivalent validation MLM loss alongside better external performance would support a transfer benefit even without a sequence-prediction gain. This pilot compares objectives at one model size and training seed.

**External validation.** The functional endpoints are the paired within-assay correlations on the prespecified full-context ProteinGym panel and EC-label retrieval on CLEAN New-392. Report the full-context activity subset separately. DeepLoc HPA measures localization using a fixed linear probe, and TAPE supplies a remote-fold positive control. See the [deployment recipe](README.md) for assay-panel counts, exclusions, windowed analyses, the sequence-similarity baseline, and comparison commands.


## Reading the result

**Primary endpoint:** the paired difference in long-range contact precision at L/5 on the published test representatives. Fit identical low-rank probes on geometry-backed training proteins with frozen embeddings, a common seed, 2,000 updates and identical row order. Score all evaluable upper-triangle pairs at sequence separation ≥24 with both endpoints confident. Rank by predicted distance within each protein; count the fraction of Cα contacts in the top L/5, or all eligible pairs when fewer exist. Report the macro mean over scorable proteins and its denominator.

**Secondary endpoints:** held-out masked-AA negative log likelihood, and the fresh 3Di probe’s per-protein accuracy on clean sequence embeddings. The script reports paired bootstrap intervals over held-out representatives. These intervals describe variation across evaluated proteins, conditional on this training seed. The two-arm result estimates the joint contribution of the structural objectives. Separating the 3Di contribution from the pair loss requires the optional matched `--arm 3di` run. It is outside the initial training budget.

**Transfer back to the proposal.** The original 1,780-protein pilot improved held-out PSSM KL from roughly 0.786 to 0.612 with explicit profile supervision. If the archived profiles are available, a low-cost follow-up is to compare both new encoders on common, homology-screened archived profiles with a fresh identical profile probe. A separate experimental structure benchmark can distinguish recovery of AlphaFold labels from transfer to measured geometry. Use reserved evaluation hours for these after the primary readout. A gain in AFDB contact precision alone establishes neither improved human variant-effect prediction nor functional transfer.

## Review of RichPLMpipeline

Reviewed the complete tracked tree on its only remote branch, commit `be678fea486fa28c26cde72cd852457c2c1bb6fb`: 62 tracked files, including all 24 package modules, eight test modules, every tracked configuration, launcher and documentation file, the dependency metadata and the lockfile. The public tree contains code and historical validation descriptions. The proposal supplies the earlier pilot measurements.

| Area inspected | Consequence for the pilot |
|---|---|
| Source registry, planning, production workers, targets | Production preflight requires evolution, structure and latent-teacher assets. Workers search UniClust representatives, expand members, align, emit A3Ms, and build PSSM and APC-MI before attaching structure. Zeroing PSSM weights cannot skip this work. |
| Historical scaling, CLI and example configurations | The repo reports 19.1 wall-hours/M for representative search and 23.9 hours/M for MSA/target packing, versus 4.7 hours/M for the older geometry path. That's ~215 historical wall-hours for 5M or ~645 for 15M on the evolutionary route before geometry. These are configuration-specific elapsed times, not H100-hour charges. The quickstart's referenced `configs/data/*.yaml` files are absent at this commit and match its `data/` ignore rule. |
| Codecs, shards, manifests, dataset and splits | The mixed-data loader allocates dense MI and distance buffers, even for an MLM comparison. The FFT/block/diagonal/eigen codec represents evolutionary MI. Centered Cα tracks give a cheaper way to supervise geometric distances. |
| Foldseek, structure teacher and coordinate parsing | The existing worker uses structure record indexes and the private teacher vocabulary, then takes a minimum common length. The pilot fixes the published token mapping and joins complete AA identity before cropping. |
| Model, losses, trainer and resume | Keep the 100M preset's encoder dimensions, learned positions and symmetric low-rank distance head. Upstream has 115,669,163 parameters including compatibility heads. The standalone model has 114,046,504. Upstream loss construction runs an unmasked forward and a separate masked MLM forward. The pilot uses one pass and omits unused heads. Checkpoints use the standalone loader. |
| Held-out validation, ProteinGym, MiniFold and CASP15 | The original contains useful downstream benchmarks. A fresh probe for each encoder avoids scoring an untrained structural head on the control. Keep the two-arm comparison primary and reserve external benchmarks for transfer. |
| Tests, smoke builder, ROCm/Slurm, setup and packaging | All 13 original tests passed on CPU at the reviewed revision. The new kit has no import or install dependency on that checkout. Each GPU training segment fits Anvil AI's published 48-hour job limit. Checkpoint chains cover the complete pass. |

[Original repository at the reviewed commit](https://github.com/MichelNivard/RichPLMpipeline/tree/be678fea486fa28c26cde72cd852457c2c1bb6fb) · [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md) · [Anvil job limits](https://docs.rcac.purdue.edu/userguides/anvil/jobs/)

## Verification performed

- Rebuilt the fixed validation masks on the 474 published representatives. They select 9,749 residues across the retained crops. CPU fixture runs reproduced every validation point after checkpoint resume and reproduced the final curve value in the standalone evaluator. The report test generated both loss figure formats, all four paired external summaries and an accounting table using fixture Slurm records.

- Checked the dense 3Di target at every labeled crop position. On the real single-shard training sample of 19,052 proteins, fitting a modal 3Di state per amino-acid type gave 40.1% mean per-protein accuracy on the 474 published validation chains. Predicting the single most common training state gave 41.0%. The primary experiment fits both baselines again on its frozen production corpus.
- Checked the distributed loss and all parameter gradients against the single-batch reference on CPU, including four-way splits with empty ranks and incomplete geometry. A Slurm dry run verified the 20 GPU-hour calibration envelope, all three production chains, and idempotent resubmission. The two-process CPU integration test requires local Gloo sockets, unavailable in the development sandbox. H100/NCCL scaling and node-level resume remain cluster checks.

- Verified the pinned public test, validation and one training Parquet shard against the publisher's LFS digests. Packed 20,000 distinct proteins: 19,052 train, 474 validation and 474 test. The training sample contained 4,182,557 retained residues, mean 219.5.
- Inspected a contiguous sample of 12,847 native Foldcomp records from the actual companion training archive. Found 1,856 exact full-sequence matches in the partial token cohort, of which 1,844 retained confident long-range eligibility. The files are ordered and the cohort covers only one training shard. These counts verify the join, not population coverage or transfer speed.
- Ran forward and backward passes for **both full-sized models** on identical real 95- and 57-residue proteins on CPU. The initial MLM losses agreed. The joint pass used 4,273 eligible pairs in the global loss and 2,211 of those in the long-range loss. The earlier sampled implementation used 307 eligible proposals on the same batch.
- Ran the offline fixture from preparation through paired evaluation. Both arms completed exactly two passes through the fixture with the expected protein and residue counts. Global and long-range distance values and gradients agreed with explicit pair-by-pair references, including separation exactly 24. Logged joint totals equalled the arithmetic mean of the four components. A resumed CPU run was bitwise identical to uninterrupted training. The fixture verifies code paths and supplies no scientific comparison.
- Loaded all seven checksum-pinned external source files. On a partial one-shard sample of 19,052 real training candidates, the external overlap screen excluded 83 MMseqs2 matches (zero exact full-chain matches). The published EC sequence baseline returned a qualifying alignment for 353 of 391 canonical New-392 queries.
- Tested the adaptive selector and all four external evaluations with two CPU fixture encoders. Both arms traversed the same frozen production rows; the fixture calibrated with synthetic rates, and its correlations and classification metrics are software checks only.
- A complete 5M/15M build, publisher-wide geometry coverage, GPU throughput, actual Slurm scheduling and biological performance remain to be measured on the production setup.
