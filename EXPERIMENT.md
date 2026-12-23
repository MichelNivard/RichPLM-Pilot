> **Historical experiment.** This document describes the earlier screened cohorts. The [current UniRef90 protocol](README.md) compares one, five and eight losses.

# A matched test of structural and evolutionary supervision

**Question.** At the same amino-acid exposure, does adding observed 3Di states, CS219 and two Cα log-distance losses improve what a masked language model learns from a single sequence? The baseline is a conventional masked protein language model trained from scratch. Both encoders start with the same weights and train on the same ordered sequences, crops, AA masks and token-indexed learning-rate schedule. Both carry the same heads. Each active loss updates the shared encoder from the first optimizer step.

## Evidence from the 5M runs

Two earlier experiments informed the choice of training implementation and objectives. Each used five million training representatives in stages of 1M and 4M, with a learning-rate restart and retained AdamW state. Both used seed 7 and evaluated the same 36,136 fixed masked sites across 1,302 validation proteins. The last 4M training proteins received no additional similarity screen. The Anvil experiment below screens the candidate pool and trains in one continuous pass.

### H200 implementation

The [H200 comparison](https://huggingface.co/MichelNivard/RichPLM-5M-H200-147k) held initial weights, corruption seeds, batch order and learning-rate schedule fixed. Both implementations saw 925,208,106 residues over 7,483 updates with a budget of 147,456 padded tokens per step on one H200. Both trained only on masked amino acids. Loss is validation negative log likelihood in nats per masked residue.

| Implementation | Loss at 1M | Loss at 5M | Real residues/s | Peak allocated GiB |
|---|---:|---:|---:|---:|
| Compiled BF16 | 2.637174 | 2.592048 | 396,317 | 70.47 |
| Transformer Engine FP8 | 2.637216 | 2.599959 | 460,227 | 59.43 |

After 1M the loss difference was +0.000042 nats. By 5M it was +0.007911 nats for FP8 relative to BF16 (paired 95% interval +0.005935 to +0.010136). FP8 processed 16.1% more residues per second and ended with 0.79% higher perplexity. The implementations also differed in residual precision, kernels and dropout draws. The contrast measures both training implementations as a whole. Rates include compilation, in-loop checkpointing and periodic validation. The Anvil sweep measures steady training throughput separately.

For Anvil, use BF16 and test dynamically compiled transformer blocks on H100 and H200. For the original 100M preset, treat 147,456 padded tokens per H200 as a candidate. The 70.47 GiB BF16 peak covers only the MLM workload. Full pair maps, optional profile targets, distributed training and reserved memory can change what fits.

### A100 objective selection

The [A100 ablation](https://huggingface.co/MichelNivard/RichPLM-Pilot-5M-PSSM-no-linear/blob/main/comparison/comparison.json) compared objectives over 33,706 updates with a 32,768-token budget. Removing the extra long-range penalty in linear distance units lowered the seven-term model's validation loss by 0.070802 nats relative to its eight-term predecessor (paired 95% improvement interval 0.056917 to 0.088022). The current protocols omit that penalty entirely. Changing the number of terms also changes the weight per retained term.

| Recipe with current geometry | Validation loss at 5M | Difference from MLM |
|---|---:|---:|
| MLM alone | 2.580030 | — |
| Five terms without profiles | 2.525669 | −0.054362 |
| Seven terms including both profiles | 2.527195 | −0.052835 |

Adding both profiles changed loss by +0.001527 nats relative to the five-term model (paired 95% interval −0.000834 to +0.003980). This leaves the incremental benefit uncertain. The structural and transfer endpoints remain open questions. All intervals above use 2,000 paired bootstrap resamples of validation proteins and condition on a single training seed. Different batching and update counts prevent a direct hardware comparison across the two experiments.

## Primary comparison

The default joint model uses **five equally weighted losses (v9)**. All five targets come from the base dataset. CS219 provides discrete evolutionary supervision without downloading or joining separate PSSMs.

| Component | Sequence MLM | Default joint model (v9) |
|---|---|---|
| Input, including inference | AA IDs and padding mask | Identical |
| Masked-AA loss | 15% selected, 80/10/10 mask/random/keep | Identical |
| 3Di target | — | Cross-entropy over 20 states at every labeled residue in the crop |
| CS219 target | — | Cross-entropy over 219 evolutionary profile states at every labeled residue in the crop |
| Global log distance | — | Squared log-distance error on all confident Cα pairs with targets capped at 64 Å |
| Long-range log distance | — | Squared log-distance error on confident pairs at sequence separation ≥24 with uncapped targets |
| Encoder | [Selected size and context](LEGACY.md#choose-model-size-and-context), default 16 layers, width 768, 12 heads, FFN 3,072, 512 positions | Identical |
| Default weighting | AA × 1 | 1/5 each for MLM, 3Di, CS219, global log distance and long-range log distance |

Omit `--profiles` from both `cohort.py` commands for v9. Keep one protocol through calibration and production. Verified inputs with unchanged sources and settings can be reused. A frozen v10 production plan stays v10. Switching protocols requires fresh pack and run directories, new calibration measurements, a new production manifest and fresh checkpoints.

If training finishes within the thresholds below, two additional runs use the same data and settings. The `distance` arm averages MLM and the two log-distance losses (1/3 each). The `tokens` arm averages MLM, 3Di and CS219 (1/3 each). These arms isolate the two groups of auxiliary targets in v9. In v10 only the joint arm uses profiles, so isolating their contribution would require a separate matched five-term run.

At 100M and 512 residues, every v9 arm instantiates the same 114,214,915 parameters. The two optional v10 profile heads add 30,760 parameters for a total of 114,245,675 in each v10 arm. The calibration pack fixes size and context. Each model uses attention heads of width 64, a feed-forward width four times the encoder width and distance rank 128. The 1B preset uses a peak learning rate of 0.0001 in both arms. Smaller models use 0.0003. After linear warmup over the first 3% of the planned residues, cosine decay takes the rate to 10% of its peak. Historical checkpoints without context metadata have 512 positions.

Every pre-norm Transformer layer has full bidirectional self-attention over the crop. The encoder uses learned absolute positions, GELU feed-forward layers and a single residual stream. Only the MLM classifier runs for sequence-only training. All arms use the same AA corruption, model initialization and dropout seed policy.

CS219 discretizes evolutionary profile columns. Its 219 logits come from a linear projection of the final hidden state, parallel to the MLM and 3Di classifiers. A profile state is a lossy summary of a full MSA-derived column. Keeping separate outputs lets the encoder learn from a compressed label without requiring the MLM probability vector to reproduce that compression. Both dense classifiers average cross-entropy over their own valid labels, including visible AA positions. The 3Di undefined value 20 and CS219 ANY value 219 carry no loss. The two masks are independent.

### Optional full profile supervision (v10)

For the seven-loss experiment, follow the [v10 preparation instructions](LEGACY.md#optional-v10-profile-supervision) and pass `--profiles PATH` to both `cohort.py` calls. The joint model adds independent forward KL losses on amino-acid and 3Di distributions to the five terms above. All seven terms have coefficient 1/7. The MLM baseline still uses only the masked amino-acid loss.

For each aligned position the companion dataset encodes two 20-state distributions. The alignments are the released UniRef30 cluster alignments. A well-supported invariant column and a highly variable column both contribute. The representative can contribute to its own profile. The weights describe the frequency of observations among available homologues, with no interpretation as a conformational ensemble. For either alphabet, divide the 20 bytes by 255 to obtain the empirical distribution $P_i$. A separate linear map of the final hidden state and softmax gives $Q_i$. The objective for that alphabet is

$$
w_i = \frac{(n_i-1)_+}{(n_i-1)_+ + 4},
\qquad
L = \frac{\sum_i w_i D_{\mathrm{KL}}(P_i\,\|\,Q_i)}{\sum_i w_i}.
$$

Use `aa_support` and `three_di_support` independently. These count contributing rows, including the representative when usable. Subtracting one in the reliability formula gives singleton columns zero weight. It leaves the stored probabilities intact. The constant 4 sets half weight at depth 5. This is a prespecified heuristic. Related rows are dependent and the count is not an effective sample size. The input frequencies already use position-based Henikoff sequence weights. Additional weighting here controls the relative contribution of each column to its head's loss. Normalize over the complete logical batch across devices. If a denominator is zero the corresponding term contributes zero and its coefficient stays fixed.

A single AA corruption serves the whole model. Both profile heads train on every supported position in that pass. Copying the representative predicts zero probability mass on alternatives. The held-out diagnostic compares this baseline with the AA profile head's absolute error for $1-P_i(a_i)$, restricted to visible sites outside the MLM selection. Always report the full-distribution KL as well. A correct total mass can still be assigned to the wrong alternatives. Held-out profile scores describe the trained heads. The matched primary learning curves use only masked-AA negative log likelihood.

### Structural supervision

3Di describes the tertiary environment of one residue. Two residues with similar local states can still be far apart. The pair objective asks where sequence-distant residues sit relative to one another. We never feed a ground-truth 3Di token into the encoder, even at unmasked residues. This avoids revealing a masked amino acid through an aligned structural input. A single forward pass on corrupted AA inputs serves all objectives. The native AA remains available at most positions. For both alphabets we compare a fresh frozen-encoder probe to training-fitted global and per-AA majority states.

The pack stores three centered float16 Cα coordinates per residue. Both geometry arms reconstruct every confident unordered pair in each crop using one target map. With $m$ endpoints at pLDDT ≥70, the global set $G$ has $m(m-1)/2$ pairs. The long-range set $R$ is the subset at $|i-j|\geq24$. For raw symmetric head score $z$, use $\hat d=10\,\mathrm{softplus}(z)$ in Å. This gives a positive, unbounded distance with a stable gradient for large scores. The global log loss caps only its target at $c(d)=\min(d,64)$. All predictions remain uncapped. The long-range term uses uncapped targets. With distances in Å, the two losses are

$$
L_G=\operatorname{mean}_G[(\log(1+\hat d)-\log(1+c(d)))^2],
\quad L_R=\operatorname{mean}_R[(\log(1+\hat d)-\log(1+d))^2].
$$

Capped pairs remain in the global denominator. Predictions above 64 Å receive a corrective gradient from the global loss, even for pairs less than 24 residues apart. For true distances above 64 Å, this term pulls predictions toward 64 Å while the long-range term pulls eligible predictions toward the full distance.

Each term averages squared errors within a protein and then averages eligible proteins. When the batch has no eligible protein for a term, that term contributes zero and the coefficients stay fixed. Nearby pairs enter the global term alone. Sequence-distant pairs enter both terms, even when close in space.

Assess the native head's signed error by true distance on validation, especially below 8 Å and above 64 Å. In `distance_calibration.csv`, positive `bias_A` means overprediction. These diagnostic averages pool pairs within bins. Comparing errors conditioned on true distance describes compression of the predictions. It does not by itself establish statistical miscalibration conditional on predictions. Compare the fresh probes across arms and use the native heads only for diagnostics within geometry-trained arms.

The distance head projects each residue embedding to two vectors of width 128, averages the two endpoint orderings and adds a learned sequence-separation bias. This parameterization can score a complete map. Its width places no limit on how many pairs receive supervision. Batched matrix multiplication constructs scores without a pair-by-128 feature tensor. The score and target matrices require memory proportional to the squared crop length. These matrices exist only during the batch, and the 512-residue cap bounds their size.

For local checks outside production, `--distance-mode sampled` draws 256 unordered pair proposals uniformly with replacement per crop and filters for confidence. The global term uses every eligible proposal and the long-range term uses the eligible proposals at separation ≥24. This reduces pair-head computation and introduces sampling variance. The wall-time difference needs to be measured with the final pack on the allocated GPU. Probe fitting follows the same evaluation protocol for both frozen encoders. Each fresh distance probe keeps the uncapped log-distance objective over all eligible pairs for comparability, and the primary contact test ranks only pairs separated by ≥24 residues. AlphaFold confidence filtering is residue-level and does not resolve uncertain inter-domain orientation.

### Checking gradients

Use `python check_scale.py "$cal" --padded-tokens 1024` for an optional CPU check of the active joint losses at initialization. Gradient magnitudes can change substantially across batches and over training. This diagnostic leaves the training coefficients fixed. Use the paired validation curves and distance calibration table to assess the trained models.

## Data sources

| Source | Available supervision | Role in this experiment |
|---|---|---|
| [UniRef30–AFDB](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) | Full sequence, 3Di, CS219, Cα triples and pLDDT in one aligned record | Primary source. Freeze a commit and use its verified shards only. |
| [UniRef30 evolutionary profiles](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) | AA and 3Di probabilities, separate per-site support and cluster totals | Optional v10 only. Pin before calibration. |
| ProstT5 paired release | 17,070,828 train rows, 474 validation and 474 test. AA and observed Foldseek 3Di token IDs aligned by position. Upstream sequence and structure clustering, with whole clusters assigned to splits. | Historical four-loss baseline. The two Parquet tracks lack accessions and coordinates. |
| Matching ProstT5 Foldcomp deposit | 63.8 GB compressed archive covering train, validation and test structures | Geometry for the legacy ProstT5 path. A bounded local scan and full-sequence hash join replace millions of API calls. |
| SaProt AF2_UniRef50 | Roughly 40M training proteins in the authors' description. Structure-aware vocabulary derived from AlphaFold structures | Alternative if UniProt identifiers or different coverage matter. Separate the alternating AA/structure fields, handle masked states and supply coordinates for pairs. CS219 requires a separate join. |
| Foldseek AFDB50 | Prebuilt structural database. Archive listing gives about 114 GiB compressed | Attractive if it is already staged. AA, 3Di and Cα records can share a numeric key. Verify encoding, release, split membership and confidence availability before switching. |
| AFDB-1.6M / AFDB-24M | 1.68M representatives or ~24M structures, with structural cluster IDs and mmCIF. The larger mirror estimates ~1.2 TB | Useful for a new coordinate-rich cohort or independent holdout. More download and token extraction work. |
| TEDBench AFDB | ~750k aligned backbones with per-residue confidence | Smaller candidate for geometry transfer. Screen overlap with pretraining families before interpreting a transfer result. |

[ProstT5 data and split construction](https://huggingface.co/datasets/Rostlab/ProstT5Dataset) · [ProstT5 paper](https://doi.org/10.1093/nargab/lqae150) · [Foldcomp deposit](https://zenodo.org/records/14361626) · [SaProt](https://github.com/westlake-repl/SaProt) · [Foldseek database sizes](https://opendata.mmseqs.org/foldseek/) · [AFDB-1.6M](https://huggingface.co/datasets/timodonnell/afdb-1.6M) · [AFDB-24M](https://huggingface.co/datasets/timodonnell/afdb-24M) · [TEDBench](https://huggingface.co/datasets/TEDBench/afdb)

## Local preparation and quality control

1. `uniref.py` pins the build manifest, verifies the published SHA-256 and row count of every selected shard, then reads bounded Arrow batches. Validate the amino-acid digest, lengths, token ranges, Cα triples and confidence scores. Keep canonical chains with at least 30 residues. Deduplicate by full-chain identity.
2. Assign splits from the first 64 bits of the full ASCII sequence SHA-256, read big-endian modulo 10,000. Buckets 0 and 1 designate validation and test respectively. All other buckets are training candidates. This assignment survives new uploads and exact duplicates. The internal splits measure generalization to held-out sequences. They carry no guarantee of structural or family separation. The external evaluation applies its own sequence screen to the training pool.
3. Choose one deterministic crop of up to the selected 512, 768 or 1,024 residues per chain. Apply the same start and length to all tracks. The source supplies Foldcomp-reconstructed coordinates and confidence, with the precision described in its dataset card. Apply the pLDDT threshold before centering and storing Cα coordinates. Missing endpoints become NaN. Store AA, 3Di and CS219 in three bytes per residue and the coordinates in six. Reconstruct pair targets in the minibatch.
4. `screen.py` uses full chains against the external holdouts. `cohort.py` copies the aligned tracks for the selected cohort, indexes geometry and fits the two majority lookups from the selected training rows alone. Use the same pack and its nested geometry directory for both arms. The calibration and production manifests bind the snapshot, screening results and sampling seed. Changing the source or supervision requires a fresh calibration.
5. **Optional v10 only.** `profiles.py` pins the companion manifest and verifies each needed shard. Skip a shard only if the manifest certifies zero sites of depth ≥2 for both tracks. The CPU packer indexes the selected base IDs and streams the separate profile collection. Check exact ID, representative accession, full length and ASCII sequence SHA-256 before cropping. The protein totals bound per-position support. A column must sum to 255 with positive support and zero otherwise. Track pointers preserve the selected row order even for missing profiles. A snapshot in progress may have nonrandom coverage. The manifest records each split's coverage among the selected crops. The external screen covers representatives. The profiles do not enumerate individual members, so overlap through an alignment member cannot be excluded.

## Spending 1,000 GPU-hours

| Use | Ceiling | Decision |
|---|---:|---|
| Training | 800 h | Two primary arms and up to two conditional runs, all with identical exposure |
| Calibration and sizing | 20 h | Reserve up to 18 GPU-hours for batch and execution-mode trials on 1, 2 and 4 GPUs. Keep 2 hours in reserve. |
| Evaluation | 120 h | Held-out masked AA and shared frozen probes first, external experimental transfer next |
| Recovery or confirmatory work | 60 h | Cover interruptions or a matched short-seed replication following the primary result |
| **Total** | **1,000 h** | These are spending ceilings. Surplus can stay unspent. |

**Conditional allocation.** The primary pair can spend up to 400 GPU-hours apiece. When both complete in ≤200 GPU-hours each, the distance arm gets up to 400. When all three finish in ≤200 each, the token arm gets up to 200. The worst-case totals are 400 + 400, 200 + 200 + 400 or 200 + 200 + 200 + 200. The launcher counts actual elapsed time multiplied by allocated GPUs for all registered attempts, including failed ones. Each arm must finish the original pass. Only the two primary arms enter the throughput race and calendar estimates. Optional runs start sequentially after their prerequisites finish. Reserve six evaluation jobs per arm at eight hours per primary job and two hours per optional job.

**Planning.** For a corpus with $T$ nonpadding residues and measured per-GPU throughput $r$, budget $T/(3600 \times 0.9 \times r)$ GPU-hours per arm plus segment startup costs. Divide aggregate throughput by GPU count before applying this formula. Use both local calibration measurements. The H200 MLM runs did not exercise the geometry head.

**Calibration.** Draw up to 100,000 eligible proteins after external screening. Use the joint arm to screen up to seven padded batch sizes per GPU in eager and compiled modes. Two initial batches at the selected maximum length exercise the largest length bucket with and without initialized optimizer state. For throughput, discard the first ten steps and use total unpadded residues divided by total elapsed time over the remaining complete logging intervals. Require at least a minute of measurements and peak PyTorch reserved memory ≤90% on every rank. Record the largest completed, largest safe and fastest safe tested batch separately. The [deployment recipe](LEGACY.md) gives the trial schedule.

**Decision rule.** For each GPU count, consider settings within 5% of peak safe joint throughput. Prefer 147,456 padded tokens per GPU with compiled blocks on H200 if that configuration qualifies. Otherwise prefer the smallest qualifying global batch. Confirm the selected setting on both primary arms. Rank confirmed pairs by the slower arm's residues per GPU-second. Among pairs reaching 95% of the best rate, prefer the smallest global batch, then shorter projected calendar time. A specified calendar deadline gives priority to the largest common cohort that fits, including assumed queue delays. Neither validation nor external scores influence the selection. Batch size changes the number of optimizer updates in a pass. The manifest records this number for each confirmed alternative.

**Matched exposure.** Per arm, deduct observed startup overhead for each segment from the available time under 400 GPU-hours, then use 90% of measured throughput. Freeze the longest prefix of the seeded order whose cropped length fits both budgets. Every arm uses the same manifest once. Compare projected hours against Slurm accounting when reporting results.

**Evidence for a larger allocation.** Compare validation masked-AA loss on identical held-out positions at matched cumulative training residues. Record initialization, 1%, 2%, and 5% increments through the final complete pass. Use the paired protein bootstrap for pointwise intervals on the difference. Present the final external transfer scores alongside these curves and the actual training GPU-hours from Slurm. Equivalent validation MLM loss alongside better external performance would support a transfer benefit even without a sequence-prediction gain. This pilot compares objectives at one model size and training seed.

**External validation.** The functional endpoints are the paired within-assay correlations on the prespecified full-context ProteinGym panel and EC-label retrieval on CLEAN New-392. Report the full-context activity subset separately. DeepLoc HPA measures localization using a fixed linear probe, and TAPE supplies a remote-fold positive control. See the [deployment recipe](LEGACY.md) for assay-panel counts, exclusions, windowed analyses, the sequence-similarity baseline, and comparison commands.


## Reading the result

**Primary endpoint.** Measure the paired difference in long-range contact precision at L/5 on the held-out test representatives. Fit identical low-rank probes on geometry-backed training proteins with frozen embeddings, a common seed, 2,000 updates and identical row order. Score all evaluable upper-triangle pairs at sequence separation ≥24 with both endpoints confident. Rank by predicted distance within each protein and count the fraction of Cα contacts in the top L/5, or all eligible pairs when fewer exist. Report the macro mean over scorable proteins and its denominator.

**Secondary endpoints.** Measure held-out masked-AA negative log likelihood and the per-protein accuracy of fresh 3Di and CS219 probes on clean sequence embeddings. For each probe report the gain over predicting the modal state for the observed amino acid. The script reports paired bootstrap intervals over held-out representatives. These intervals describe variation across evaluated proteins, conditional on this training seed. The pilot estimates the combined effect of structural and evolutionary supervision. Estimating the incremental effect of profile supervision requires a matched v9 versus v10 comparison with the same data, observed 3Di, CS219 and geometry.

**Transfer back to the proposal.** The original 1,780-protein pilot improved held-out PSSM KL from roughly 0.786 to 0.612 with explicit profile supervision. If the archived profiles are available, a low-cost follow-up is to compare both new encoders on common, homology-screened archived profiles with a fresh identical profile probe. A separate experimental structure benchmark can distinguish recovery of AlphaFold labels from transfer to measured geometry. Use reserved evaluation hours for these after the primary readout. A gain in AFDB contact precision alone establishes neither improved human variant-effect prediction nor functional transfer.

## Review of RichPLMpipeline

Reviewed the complete tracked tree on its only remote branch, commit `be678fea486fa28c26cde72cd852457c2c1bb6fb`. The review covered 62 tracked files, including all 24 package modules, eight test modules, every tracked configuration, launcher and documentation file, the dependency metadata and the lockfile. The public tree contains code and historical validation descriptions. The proposal supplies the earlier pilot measurements.

| Area inspected | Consequence for the pilot |
|---|---|
| Source registry, planning, production workers, targets | Production preflight requires evolution, structure and latent-teacher assets. Workers search UniClust representatives, expand members, align, emit A3Ms, and build PSSM and APC-MI before attaching structure. Zeroing PSSM weights cannot skip this work. |
| Historical scaling, CLI and example configurations | The repo reports 19.1 wall-hours/M for representative search and 23.9 hours/M for MSA/target packing, versus 4.7 hours/M for the older geometry path. That's ~215 historical wall-hours for 5M or ~645 for 15M on the evolutionary route before geometry. These were elapsed times on the original hardware. The quickstart's referenced `configs/data/*.yaml` files are absent at this commit and match its `data/` ignore rule. |
| Codecs, shards, manifests, dataset and splits | The mixed-data loader allocates dense MI and distance buffers, even for an MLM comparison. The FFT/block/diagonal/eigen codec represents evolutionary MI. Centered Cα tracks give a cheaper way to supervise geometric distances. |
| Foldseek, structure teacher and coordinate parsing | The existing worker uses structure record indexes and the private teacher vocabulary, then takes a minimum common length. The pilot fixes the published token mapping and joins complete AA identity before cropping. |
| Model, losses, trainer and resume | Keep the 100M preset's encoder dimensions, learned positions and symmetric low-rank distance head. Upstream has 115,669,163 parameters including compatibility heads. The first standalone model had 114,046,504. Version 9 has 114,214,915 including CS219. Version 10 has 114,245,675 including both profile heads. Upstream loss construction runs an unmasked forward and a separate masked MLM forward. The pilot uses one pass and omits unused heads. Checkpoints use the standalone loader. |
| Held-out validation, ProteinGym, MiniFold and CASP15 | The original contains useful downstream benchmarks. A fresh probe for each encoder avoids scoring an untrained structural head on the control. Keep the two-arm comparison primary and reserve external benchmarks for transfer. |
| Tests, smoke builder, ROCm/Slurm, setup and packaging | All 13 original tests passed on CPU at the reviewed revision. The new kit has no import or install dependency on that checkout. Each GPU training segment fits Anvil AI's published 48-hour job limit. Checkpoint chains cover the complete pass. |

[Original repository at the reviewed commit](https://github.com/MichelNivard/RichPLMpipeline/tree/be678fea486fa28c26cde72cd852457c2c1bb6fb) · [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md) · [Anvil job limits](https://docs.rcac.purdue.edu/userguides/anvil/jobs/)

## Verification on UniRef30–AFDB

- A historical check of the profile loader used the [first verified profile shard](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles/blob/1661984e86ee8edb967bcc29f4f2a1d543cd7219/data/part-000000.parquet) and the pinned base shard `part-000001.parquet`. The first profile shard matched 1,181 training representatives, including 90 cropped chains. Checked all 297,611 eligible AA columns and 290,267 eligible 3Di columns against the original Parquet probabilities and support. The sample selected an ID range and is unsuitable for estimating overall coverage.
- Added the first 25 training rows above that ID range to check missing profiles. Small CPU models completed 183 identical updates across 1,206 proteins and 306,615 residues per arm. Validation masks, initial MLM scores and 23 exposure points matched. A separate full-size CPU gradient audit on five batches of up to 1,024 padded tokens (4,280 residues) gave median encoder-output gradient norms of 0.01784 for the AA profile, 0.01857 for the 3Di profile, 0.01956 for observed 3Di and 0.01970 for CS219. These checks support testing the equal weights. Actual validation performance and throughput require training runs.
- For the optional v10 protocol, `python smoke_profiles.py` checks a shuffled companion with absent rows and one long chain, fractional weights, gradients on visible sites, empty ranks, snapshot mismatch, checksum and identity failures, simulated calibration, optional-arm objectives, validation diagnostics and exact resume.

- `python smoke_sweep.py` checks warmup at 512 and 1,024 residues with a small CPU model. A simulated Slurm submission and synthetic GPU measurements exercise the 18-hour ceiling, out-of-memory stops, unsafe batches, incomplete trials, the 95% rule and transfer of the selected batch to training. Measure GPU memory and throughput on the allocated nodes.
- Checked the [first production shard](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/blob/c64a42115b909f2b8b100c0d8c72cdf97f54c886/data/part-000001.parquet) against the pinned manifest. Its 93,259 rows produced 93,128 training candidates, eight validation and ten test proteins after 113 short-chain exclusions. The training pool contained 17,389,085 cropped residues.
- **How much can residue identity explain?** As a diagnostic on this shard, we reserved 10,000 of the 93,128 training candidates using `np.random.default_rng(7).choice(93128, 10000, replace=False)`. On the remaining candidates we fit the modal label for each amino acid. On the reserved subset, averaging accuracy per protein gave **69.3% for CS219** and **32.8% for 3Di**. A single global majority state gave 6.8% and 29.8% respectively. These are first-shard lookups. Each production probe gets a new baseline fitted on the actual frozen training cohort.
- Checked full-size CPU forward/backward passes on two real proteins. The initial MLM losses agreed. There were 160 CS219 and 156 defined 3Di targets. A CS219-only backward pass in the gradient fixture reached the shared encoder and CS219 projection, leaving the other classifiers without gradients.
- A small CPU encoder completed one matched pass per arm on 64 real rows (11,630 residues). The resumed joint model reproduced uninterrupted weights bit for bit. Ran fixed-mask validation, both fresh residue probes, the contact probe, paired comparisons and the validation plot. These are software checks. Production throughput and biological performance require the Anvil run.
- The four-way CPU gradient check covered uneven and empty shards. Use `python smoke_parallel.py --math-only` for this check and `python smoke_parallel.py` for the two-process test where loopback sockets are available. The external fixture exercised MMseqs2 screening, simulated throughput, both arms, four paired evaluations and allocation reporting.

## Historical checks with ProstT5

- Rebuilt the fixed validation masks on the 474 published representatives. They select 9,749 residues across the retained crops. CPU fixture runs reproduced every validation point after checkpoint resume and reproduced the final curve value in the standalone evaluator. The report test generated both loss figure formats, all four paired external summaries and an accounting table using fixture Slurm records.

- Checked the dense 3Di target at every labeled crop position. On the real single-shard training sample of 19,052 proteins, fitting a modal 3Di state per amino-acid type gave 40.1% mean per-protein accuracy on the 474 published validation chains. Predicting the single most common training state gave 41.0%. The primary experiment fits both baselines again on its frozen production corpus.
- Checked the distributed loss and all parameter gradients against the single-batch reference on CPU, including four-way splits with empty ranks and incomplete geometry. A Slurm dry run verified the 20 GPU-hour calibration envelope, all three production chains, and idempotent resubmission. The two-process CPU integration test requires local Gloo sockets. NCCL scaling and node-level resume remain cluster checks.

- Verified the pinned public test, validation and one training Parquet shard against the publisher's LFS digests. The 20,000 distinct proteins comprised 19,052 training, 474 validation and 474 test rows. The training sample contained 4,182,557 retained residues, mean 219.5.
- Inspected a contiguous sample of 12,847 native Foldcomp records from the actual companion training archive. Found 1,856 exact full-sequence matches in the partial token cohort, of which 1,844 retained confident long-range eligibility. The files are ordered and the cohort covers only one training shard. These counts verify the join, not population coverage or transfer speed.
- Ran forward and backward passes for **both full-sized models** on identical real 95- and 57-residue proteins on CPU. The initial MLM losses agreed. The joint pass used 4,273 eligible pairs in the global loss and 2,211 of those in the long-range loss. The earlier sampled implementation used 307 eligible proposals on the same batch.
- Ran the offline fixture from preparation through paired evaluation. Both arms completed exactly two passes through the fixture with the expected protein and residue counts. Global and long-range distance values and gradients agreed with explicit pair-by-pair references, including separation exactly 24. Logged joint totals equalled the arithmetic mean of the four components. A resumed CPU run was bitwise identical to uninterrupted training. The fixture verifies code paths and supplies no scientific comparison.
- Loaded all seven checksum-pinned external source files. On a partial one-shard sample of 19,052 real training candidates, the external overlap screen excluded 83 MMseqs2 matches (zero exact full-chain matches). The published EC sequence baseline returned a qualifying alignment for 353 of 391 canonical New-392 queries.
- Tested the adaptive selector and all four external evaluations with two CPU fixture encoders. Both arms traversed the same frozen production rows. The fixture calibrated with synthetic rates, and its correlations and classification metrics are software checks only.
