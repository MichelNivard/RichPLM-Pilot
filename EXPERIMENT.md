# A matched test of structural and evolutionary supervision

**Question.** At the same AA training exposure, does teaching a sequence encoder structural states, long-range geometry, CS219 and full sequence and structural profiles improve what it learns from a single sequence? The baseline is a conventional masked protein language model trained from scratch. Both encoders start with the same weights and train on the same ordered sequences, crops, AA masks and token-indexed learning-rate schedule. Both carry the same heads. Each active loss updates the shared encoder from the first optimizer step.

## Primary comparison

| Component | Sequence MLM | Joint model |
|---|---|---|
| Input, including inference | AA IDs and padding mask | Identical |
| Masked-AA loss | 15% selected, 80/10/10 mask/random/keep | Identical |
| 3Di target | — | Cross-entropy over 20 states at every labeled residue in the crop |
| CS219 target | — | Cross-entropy over 219 evolutionary profile states at every labeled residue in the crop |
| AA profile | — | Forward KL on 20 AA probabilities at every supported site, including visible residues |
| 3Di profile | — | Forward KL on 20 structural probabilities using its own per-site support |
| Pair geometry | — | Global log, long-range log and long-range linear Cα distance losses from one symmetric head with 128-dimensional projections |
| Encoder | 16 pre-norm layers, width 768, 12 heads, FFN 3,072, 512-position maximum | Identical |
| Default weighting | AA × 1 | ⅛ each for MLM, 3Di, CS219, both profiles and the three distance terms |

If training finishes within the thresholds below, two additional runs use the same data and settings. The `distance` arm averages MLM and the three distance losses (¼ each). The `tokens` arm averages MLM, 3Di and CS219 (⅓ each). These controls preserve their original objectives. The v8 joint arm adds both profiles, so the four runs no longer form a two-by-two factorial experiment. Comparing the joint arm to MLM estimates the effect of the combined recipe. Isolating profile supervision requires an additional six-term run on the same rows with matching batch size and training exposure.

Every v8 arm instantiates the same 114,245,675 parameters. The two profile heads together add 30,760 to the original 114,214,915. Every pre-norm Transformer layer has full bidirectional self-attention over the crop. The encoder uses learned absolute positions, GELU feed-forward layers and a single residual stream. Only the MLM classifier runs for sequence-only training. All arms use the same AA corruption, model initialization and dropout seed policy.

CS219 discretizes evolutionary profile columns. Its 219 logits come from a linear projection of the final hidden state, parallel to the MLM and 3Di classifiers. A profile state is a lossy summary of a full MSA-derived column. Keeping separate outputs lets the encoder learn from a compressed label without requiring the MLM probability vector to reproduce that compression. Both dense classifiers average cross-entropy over their own valid labels, including visible AA positions. The 3Di undefined value 20 and CS219 ANY value 219 carry no loss. The two masks are independent.

### Full profile supervision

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

The pack stores three centered float16 Cα coordinates per residue. Both geometry arms reconstruct every confident unordered pair in each crop using one target map. With $m$ endpoints at pLDDT ≥70, the global set $G$ has $m(m-1)/2$ pairs. The long-range set $R$ is the subset at $|i-j|\geq24$. For raw symmetric head score $z$, use $\hat d=10\,\mathrm{softplus}(z)$ in Å. This gives a positive, unbounded distance with a stable gradient for large scores. The global log loss caps only its target at $c(d)=\min(d,64)$. All predictions remain uncapped. The two long-range losses use the uncapped values. With distances in Å, the three losses are

$$
L_G=\operatorname{mean}_G[(\log(1+\hat d)-\log(1+c(d)))^2],
\quad L_R=\operatorname{mean}_R[(\log(1+\hat d)-\log(1+d))^2],
\quad L_{R,\mathrm{linear}}=\operatorname{mean}_R[(\hat d-d)^2]/256.
$$

Capped pairs remain in the global denominator. Predictions above 64 Å receive a corrective gradient from the global loss, even for pairs less than 24 residues apart. For true distances above 64 Å, this term pulls predictions toward 64 Å while both long-range terms pull eligible predictions toward the full distance.

Each term averages squared errors within a protein and then averages eligible proteins. When the batch has no eligible protein for a term, that term contributes zero and the coefficients stay fixed. Nearby pairs enter the global term alone. Sequence-distant pairs enter all three terms, even when close in space.

The raw long-range mean squared error is in Å². Multiplying by 1/256 before averaging the active terms limits its influence on early updates. Squared error still favours the conditional mean for ambiguous pairs. Assess the native head's signed error by true distance on validation, especially below 8 Å and above 64 Å. In `distance_calibration.csv`, positive `bias_A` means overprediction. These diagnostic averages pool pairs within bins. Comparing errors conditioned on true distance describes compression of the predictions. It does not by itself establish statistical miscalibration conditional on predictions. Compare the fresh probes across arms and use the native heads only for diagnostics within geometry-trained arms.

The distance head projects each residue embedding to two vectors of width 128, averages the two endpoint orderings and adds a learned sequence-separation bias. This parameterization can score a complete map. Its width places no limit on how many pairs receive supervision. Batched matrix multiplication constructs scores without a pair-by-128 feature tensor. The score and target matrices require memory proportional to the squared crop length. These matrices exist only during the batch, and the 512-residue cap bounds their size.

For local checks outside production, `--distance-mode sampled` draws 256 unordered pair proposals uniformly with replacement per crop and filters for confidence. The global term uses every eligible proposal and both long-range terms use the eligible proposals at separation ≥24. This reduces pair-head computation and introduces sampling variance. The wall-time difference needs to be measured with the final pack on the H100. Probe fitting follows the same evaluation protocol for both frozen encoders. Each fresh distance probe keeps the uncapped v5 log-distance objective over all eligible pairs for comparability, and the primary contact test ranks only pairs separated by ≥24 residues. AlphaFold confidence filtering is residue-level and does not resolve uncertain inter-domain orientation.

## Choosing the linear loss scale

We retained the fixed 1/256 scaling from the v5 audit below. The audit script uses the target-only global cap and includes both profile gradients when run on a v8 pack.

In v5 we measured the Euclidean norm of the gradient of each loss with respect to the final encoder outputs. For each batch, divide the raw long-range Å² norm by the median norm of MLM, 3Di, CS219, global log and long-range log. The median of these eight ratios was 252.1. A fixed 16 Å scale gives a divisor of 256 and a median ratio of 0.985. Relative to the norm of the **sum** of the other five gradients, the scaled gradient ranged from 0.20 to 0.37. These ratios describe the initialization of the joint model on one shard. They do not guarantee balanced gradients during training or measure the effect of each loss on a subsequent optimizer update. A separate 512-token batch from the small smoke-test pack gave a scaled ratio of 4.74 relative to the median individual loss and 0.61 relative to the other five gradients combined. Individual batches can vary substantially.

| Padded tokens | Batches | Protein presentations | Residues | Median ratio before scaling | After scaling |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 6 | 37 | 4,870 | 200.8 | 0.78 |
| 8,192 | 2 | 96 | 13,160 | 312.9 | 1.22 |

The CPU audit used the 114M model at seed 7 with training dropout, on an 8,192-row pack drawn from the first verified shard's training pool with `np.random.default_rng(7).choice(93128, 8192, replace=False)`. The six small batches covered all length buckets. The two larger batches had bucket ceilings of 256 and 128 residues. The same protein can occur under both batching schemes. No weights were updated. Optional commands to repeat the check on your calibration pack follow.

```bash
python check_scale.py "$cal"
python check_scale.py "$cal" --padded-tokens 8192 --max-batches 2
```

Training uses a fixed scalar in `protocol.py`. There is no gradient audit in the training loop. The raw metric `distance_long_mse_A2` remains in Å² and the validation CSV uses Å throughout. Monitor both the raw and scaled errors with the held-out MLM trajectory.

## Data sources

| Source | Available supervision | Role in this experiment |
|---|---|---|
| [UniRef30–AFDB](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) | Full sequence, 3Di, CS219, Cα triples and pLDDT in one aligned record | Primary source. Freeze a commit and use its verified shards only. |
| [UniRef30 evolutionary profiles](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) | AA and 3Di probabilities, separate per-site support and cluster totals | Additional supervision for the joint model. Pin before calibration. |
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
3. Choose one deterministic crop of up to 512 residues per chain. Apply the same start and length to all tracks. The source supplies Foldcomp-reconstructed coordinates and confidence, with the precision described in its dataset card. Apply the pLDDT threshold before centering and storing Cα coordinates. Missing endpoints become NaN. Store AA, 3Di and CS219 in three bytes per residue and the coordinates in six. Reconstruct pair targets in the minibatch.
4. `screen.py` uses full chains against the external holdouts. `cohort.py` copies the aligned tracks for the selected cohort, indexes geometry and fits the two majority lookups from the selected training rows alone. Use the same pack and its nested geometry directory for both arms. The calibration and production manifests bind the snapshot, screening results and sampling seed. Changing the source or supervision requires a fresh calibration.

5. `profiles.py` pins the companion manifest and verifies each needed shard. Skip a shard only if the manifest certifies zero sites of depth ≥2 for both tracks. The CPU packer indexes the selected base IDs and streams the separate profile collection. Check exact ID, representative accession, full length and ASCII sequence SHA-256 before cropping. The protein totals bound per-position support. A column must sum to 255 with positive support and zero otherwise. Track pointers preserve the selected row order even for missing profiles. A snapshot in progress may have nonrandom coverage. The manifest records each split's coverage among the selected crops. The external screen covers representatives. The profiles do not enumerate individual members, so overlap through an alignment member cannot be excluded.

## Spending 1,000 H100-hours

| Use | Ceiling | Decision |
|---|---:|---|
| Training | 800 h | Two primary arms and up to two conditional runs, all with identical exposure |
| Calibration and sizing | 20 h | Reserve up to 18 GPU-hours for batch and execution-mode trials on 1, 2 and 4 H100s. Keep 2 hours in reserve. |
| Evaluation | 120 h | Held-out masked AA and shared frozen probes first, external experimental transfer next |
| Recovery or confirmatory work | 60 h | Cover interruptions or a matched short-seed replication following the primary result |
| **Total** | **1,000 h** | These are spending ceilings. Surplus can stay unspent. |

**Conditional allocation.** The primary pair can spend up to 400 GPU-hours apiece. When both complete in ≤200 GPU-hours each, the distance arm gets up to 400. When all three finish in ≤200 each, the token arm gets up to 200. The worst-case totals are 400 + 400, 200 + 200 + 400 or 200 + 200 + 200 + 200. The launcher counts actual elapsed time multiplied by allocated GPUs for all registered attempts, including failed ones. Each arm must finish the original pass. Only the two primary arms enter the throughput race and calendar estimates. Optional runs start sequentially after their prerequisites finish. Reserve six evaluation jobs per arm at eight hours per primary job and two hours per optional job.

**Scale check.** At 23,000 nonpadding residues per second on one GPU and a hypothetical mean crop of 220 residues, 30M proteins would take about 80 raw GPU-hours or 89 GPU-hours with 10% headroom, before segment startup costs. This illustrates the reported AMD trial rate. The actual eligible pool, lengths, hardware, throughput and evaluation costs must be measured. On multiple GPUs divide the aggregate rate by the GPU count to estimate residues per GPU-second.

**Calibration.** Draw up to 100,000 eligible proteins after external screening. Use the joint arm to screen six padded batch sizes per GPU in eager and compiled modes. Two initial 512-residue batches exercise the largest length bucket with and without initialized optimizer state. For throughput, discard the first ten steps and use total unpadded residues divided by total elapsed time over the remaining complete logging intervals. Require at least a minute of measurements and peak PyTorch reserved memory ≤90% on every rank. Record the largest completed, largest safe and fastest safe tested batch separately. The [deployment recipe](README.md) gives the trial schedule.

**Decision rule.** For each GPU count, confirm the smallest global batch within 5% of peak safe joint throughput on both primary arms. Rank confirmed pairs by the slower arm's residues per GPU-second. Among pairs reaching 95% of the best rate, prefer the smallest global batch, then shorter projected calendar time. A specified calendar deadline gives priority to the largest common cohort that fits, including assumed queue delays. Neither validation nor external scores influence the selection. Batch size changes the number of optimizer updates in a pass. The manifest records this number for each confirmed alternative.

**Matched exposure.** Per arm, deduct observed startup overhead for each segment from the available time under 400 GPU-hours, then use 90% of measured throughput. Freeze the longest prefix of the seeded order whose cropped length fits both budgets. Every arm uses the same manifest once. Compare projected hours against Slurm accounting when reporting results.

**Evidence for a larger allocation.** Compare validation masked-AA loss on identical held-out positions at matched cumulative training residues. Record initialization, 1%, 2%, and 5% increments through the final complete pass. Use the paired protein bootstrap for pointwise intervals on the difference. Present the final external transfer scores alongside these curves and the actual training GPU-hours from Slurm. Equivalent validation MLM loss alongside better external performance would support a transfer benefit even without a sequence-prediction gain. This pilot compares objectives at one model size and training seed.

**External validation.** The functional endpoints are the paired within-assay correlations on the prespecified full-context ProteinGym panel and EC-label retrieval on CLEAN New-392. Report the full-context activity subset separately. DeepLoc HPA measures localization using a fixed linear probe, and TAPE supplies a remote-fold positive control. See the [deployment recipe](README.md) for assay-panel counts, exclusions, windowed analyses, the sequence-similarity baseline, and comparison commands.


## Reading the result

**Primary endpoint:** the paired difference in long-range contact precision at L/5 on the held-out test representatives. Fit identical low-rank probes on geometry-backed training proteins with frozen embeddings, a common seed, 2,000 updates and identical row order. Score all evaluable upper-triangle pairs at sequence separation ≥24 with both endpoints confident. Rank by predicted distance within each protein; count the fraction of Cα contacts in the top L/5, or all eligible pairs when fewer exist. Report the macro mean over scorable proteins and its denominator.

**Secondary endpoints:** held-out masked-AA negative log likelihood, and fresh 3Di and CS219 probes’ per-protein accuracy on clean sequence embeddings. For each probe report the gain over predicting the modal state for the observed amino acid. The script reports paired bootstrap intervals over held-out representatives. These intervals describe variation across evaluated proteins, conditional on this training seed. The pilot estimates the combined effect of structural and evolutionary supervision. Estimating the incremental effect of profile supervision requires holding 3Di and geometry fixed and varying the evolutionary target in a follow-up.

**Transfer back to the proposal.** The original 1,780-protein pilot improved held-out PSSM KL from roughly 0.786 to 0.612 with explicit profile supervision. If the archived profiles are available, a low-cost follow-up is to compare both new encoders on common, homology-screened archived profiles with a fresh identical profile probe. A separate experimental structure benchmark can distinguish recovery of AlphaFold labels from transfer to measured geometry. Use reserved evaluation hours for these after the primary readout. A gain in AFDB contact precision alone establishes neither improved human variant-effect prediction nor functional transfer.

## Review of RichPLMpipeline

Reviewed the complete tracked tree on its only remote branch, commit `be678fea486fa28c26cde72cd852457c2c1bb6fb`: 62 tracked files, including all 24 package modules, eight test modules, every tracked configuration, launcher and documentation file, the dependency metadata and the lockfile. The public tree contains code and historical validation descriptions. The proposal supplies the earlier pilot measurements.

| Area inspected | Consequence for the pilot |
|---|---|
| Source registry, planning, production workers, targets | Production preflight requires evolution, structure and latent-teacher assets. Workers search UniClust representatives, expand members, align, emit A3Ms, and build PSSM and APC-MI before attaching structure. Zeroing PSSM weights cannot skip this work. |
| Historical scaling, CLI and example configurations | The repo reports 19.1 wall-hours/M for representative search and 23.9 hours/M for MSA/target packing, versus 4.7 hours/M for the older geometry path. That's ~215 historical wall-hours for 5M or ~645 for 15M on the evolutionary route before geometry. These are configuration-specific elapsed times, not H100-hour charges. The quickstart's referenced `configs/data/*.yaml` files are absent at this commit and match its `data/` ignore rule. |
| Codecs, shards, manifests, dataset and splits | The mixed-data loader allocates dense MI and distance buffers, even for an MLM comparison. The FFT/block/diagonal/eigen codec represents evolutionary MI. Centered Cα tracks give a cheaper way to supervise geometric distances. |
| Foldseek, structure teacher and coordinate parsing | The existing worker uses structure record indexes and the private teacher vocabulary, then takes a minimum common length. The pilot fixes the published token mapping and joins complete AA identity before cropping. |
| Model, losses, trainer and resume | Keep the 100M preset's encoder dimensions, learned positions and symmetric low-rank distance head. Upstream has 115,669,163 parameters including compatibility heads. The first standalone model had 114,046,504. Version 8 has 114,245,675 including CS219 and both profile heads. Upstream loss construction runs an unmasked forward and a separate masked MLM forward. The pilot uses one pass and omits unused heads. Checkpoints use the standalone loader. |
| Held-out validation, ProteinGym, MiniFold and CASP15 | The original contains useful downstream benchmarks. A fresh probe for each encoder avoids scoring an untrained structural head on the control. Keep the two-arm comparison primary and reserve external benchmarks for transfer. |
| Tests, smoke builder, ROCm/Slurm, setup and packaging | All 13 original tests passed on CPU at the reviewed revision. The new kit has no import or install dependency on that checkout. Each GPU training segment fits Anvil AI's published 48-hour job limit. Checkpoint chains cover the complete pass. |

[Original repository at the reviewed commit](https://github.com/MichelNivard/RichPLMpipeline/tree/be678fea486fa28c26cde72cd852457c2c1bb6fb) · [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md) · [Anvil job limits](https://docs.rcac.purdue.edu/userguides/anvil/jobs/)

## Verification on UniRef30–AFDB

- The v8 check used the [first verified profile shard](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles/blob/1661984e86ee8edb967bcc29f4f2a1d543cd7219/data/part-000000.parquet) and the pinned base shard `part-000001.parquet`. The first profile shard matched 1,181 training representatives, including 90 cropped chains. Checked all 297,611 eligible AA columns and 290,267 eligible 3Di columns against the original Parquet probabilities and support. The sample selected an ID range and is unsuitable for estimating overall coverage.
- Added the first 25 training rows above that ID range to check missing profiles. Small CPU models completed 183 identical updates across 1,206 proteins and 306,615 residues per arm. Validation masks, initial MLM scores and 23 exposure points matched. A separate full-size CPU gradient audit on five batches of up to 1,024 padded tokens (4,280 residues) gave median encoder-output gradient norms of 0.01784 for the AA profile, 0.01857 for the 3Di profile, 0.01956 for observed 3Di and 0.01970 for CS219. These checks support testing the equal weights. They cannot establish an accuracy gain or H100 throughput.
- `python smoke_profiles.py` checks a shuffled companion with absent rows and one long chain, fractional weights, gradients on visible sites, empty ranks, snapshot mismatch, checksum and identity failures, simulated calibration, optional-arm objectives, validation diagnostics and exact resume.

- `python smoke_sweep.py` checks the 512-residue warmup with a small CPU model. A simulated Slurm submission and synthetic GPU measurements exercise the 18-hour ceiling, out-of-memory stops, unsafe batches, incomplete trials, the 95% rule and transfer of the selected batch to training. H100 memory and throughput must be measured on the cluster.
- Version 6 CPU checks compared both geometry arms with their v5 counterparts on the same 64 real proteins, holding weights and masks fixed. The cap changed the global loss in 12 of 17 batches per arm. Every other component matched exactly. Both v5 runs resumed under the new code and reproduced the original final weights. These are implementation checks.
- Version 5 CPU checks covered every arm on two real proteins with the full-size encoder, then one matched pass with small encoders on 64 real proteins (11,630 residues each). The distance arm reproduced its uninterrupted weights after resume. The checks included both native and probe distance tables. The offline Slurm simulation checked the inclusive cutoff, a failed attempt, missing and unfinished jobs, checkpoint consistency, and the 800/120 GPU-hour training and evaluation ceilings. Live Anvil throughput, scheduling and transfer results remain unmeasured.
- On that two-protein batch at initialization (seed 7, dropout disabled), the norm of the gradient of the raw Å² term at the encoder output was about 19 times the norm of the sum of the other five gradients. The wider audit above was used to choose the fixed divisor.
- Checked the [first production shard](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/blob/c64a42115b909f2b8b100c0d8c72cdf97f54c886/data/part-000001.parquet) against the pinned manifest. Its 93,259 rows produced 93,128 training candidates, eight validation and ten test proteins after 113 short-chain exclusions. The training pool contained 17,389,085 cropped residues.
- **How much can residue identity explain?** As a diagnostic on this shard, we reserved 10,000 of the 93,128 training candidates using `np.random.default_rng(7).choice(93128, 10000, replace=False)`. On the remaining candidates we fit the modal label for each amino acid. On the reserved subset, averaging accuracy per protein gave **69.3% for CS219** and **32.8% for 3Di**. A single global majority state gave 6.8% and 29.8% respectively. These are first-shard lookups. Each production probe gets a new baseline fitted on the actual frozen training cohort.
- Checked full-size CPU forward/backward passes on two real proteins. The initial MLM losses agreed. There were 160 CS219 and 156 defined 3Di targets. A CS219-only backward pass in the gradient fixture reached the shared encoder and CS219 projection, leaving the other classifiers without gradients.
- A small CPU encoder completed one matched pass per arm on 64 real rows (11,630 residues). The resumed joint model reproduced uninterrupted weights bit for bit. Ran fixed-mask validation, both fresh residue probes, the contact probe, paired comparisons and the validation plot. These are software checks. Production throughput and biological performance require the Anvil run.
- The four-way CPU gradient check covered uneven and empty shards. The sandbox denied Gloo network initialization for the two-process test. Run `python smoke_parallel.py` where loopback sockets are available. The external fixture exercised MMseqs2 screening, simulated throughput, both arms, four paired evaluations and allocation reporting.

## Historical checks with ProstT5

- Rebuilt the fixed validation masks on the 474 published representatives. They select 9,749 residues across the retained crops. CPU fixture runs reproduced every validation point after checkpoint resume and reproduced the final curve value in the standalone evaluator. The report test generated both loss figure formats, all four paired external summaries and an accounting table using fixture Slurm records.

- Checked the dense 3Di target at every labeled crop position. On the real single-shard training sample of 19,052 proteins, fitting a modal 3Di state per amino-acid type gave 40.1% mean per-protein accuracy on the 474 published validation chains. Predicting the single most common training state gave 41.0%. The primary experiment fits both baselines again on its frozen production corpus.
- Checked the distributed loss and all parameter gradients against the single-batch reference on CPU, including four-way splits with empty ranks and incomplete geometry. A Slurm dry run verified the 20 GPU-hour calibration envelope, all three production chains, and idempotent resubmission. The two-process CPU integration test requires local Gloo sockets, unavailable in the development sandbox. H100/NCCL scaling and node-level resume remain cluster checks.

- Verified the pinned public test, validation and one training Parquet shard against the publisher's LFS digests. Packed 20,000 distinct proteins: 19,052 train, 474 validation and 474 test. The training sample contained 4,182,557 retained residues, mean 219.5.
- Inspected a contiguous sample of 12,847 native Foldcomp records from the actual companion training archive. Found 1,856 exact full-sequence matches in the partial token cohort, of which 1,844 retained confident long-range eligibility. The files are ordered and the cohort covers only one training shard. These counts verify the join, not population coverage or transfer speed.
- Ran forward and backward passes for **both full-sized models** on identical real 95- and 57-residue proteins on CPU. The initial MLM losses agreed. The joint pass used 4,273 eligible pairs in the global loss and 2,211 of those in the long-range loss. The earlier sampled implementation used 307 eligible proposals on the same batch.
- Ran the offline fixture from preparation through paired evaluation. Both arms completed exactly two passes through the fixture with the expected protein and residue counts. Global and long-range distance values and gradients agreed with explicit pair-by-pair references, including separation exactly 24. Logged joint totals equalled the arithmetic mean of the four components. A resumed CPU run was bitwise identical to uninterrupted training. The fixture verifies code paths and supplies no scientific comparison.
- Loaded all seven checksum-pinned external source files. On a partial one-shard sample of 19,052 real training candidates, the external overlap screen excluded 83 MMseqs2 matches (zero exact full-chain matches). The published EC sequence baseline returned a qualifying alignment for 353 of 391 canonical New-392 queries.
- Tested the adaptive selector and all four external evaluations with two CPU fixture encoders. Both arms traversed the same frozen production rows; the fixture calibrated with synthetic rates, and its correlations and classification metrics are software checks only.
