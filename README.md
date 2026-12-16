# RichPLM Pilot

Does a protein language model learn more from the same sequences when it also predicts how sequence and structure vary among related proteins? Two 114M-parameter encoders start with the same weights and see exactly the same corrupted amino-acid sequences. Both learn to recover masked amino acids. The joint model also learns 3Di, CS219, Cα distances and two full evolutionary profiles. Only the amino-acid sequence is needed at inference.

## What the profiles teach

Imagine a leucine that is visible to the model. At one site almost every aligned sequence has leucine. At another, leucine accounts for 55% of the weighted observations, isoleucine 30% and valine 15%. Copying the input misses the 45% probability on other residues. **Both profile heads predict all 20 probabilities at every supported position, including visible and conserved sites.** MLM keeps its original corruption and prediction task.

The [base dataset](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) includes CS219, a compact HH-suite representation of evolutionary context. The [companion dataset](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) supplies weighted amino-acid and Foldseek 3Di frequencies from existing UniRef30 cluster alignments. These describe variation among the aligned members and, for 3Di, the subset with usable structures. They need no new homology search, MSA construction, structural inference or GPU preprocessing. The 3Di distribution describes variation among homologues. It cannot establish which conformations a single protein adopts.

The encoder feeds independent classifiers for MLM, observed 3Di, CS219, AA profile and 3Di profile. Neither profile goes through the MLM logits or the observed 3Di classifier. The two new heads together add 30,760 parameters. All objectives share one forward pass. The main comparison tests the combined training recipe. Isolating the benefit of the profiles would require an additional matched run omitting just those heads.

## Matched experiment

All arms learn masked amino acids. The optional arms test the distance objectives and the two token objectives separately. Each update averages the active terms with equal coefficients. Every term is active from the first update of its arm.

| Arm | Active terms | Weight per term | Launch condition |
|---|---|---:|---|
| `mlm` | MLM | 1 | Primary |
| `joint` | MLM, 3Di, CS219, AA profile, 3Di profile and all three distance losses | 1/8 | Primary |
| `distance` | MLM and all three distance losses | 1/4 | Both primary runs finish in ≤200 GPU-hours **each** |
| `tokens` | MLM, 3Di and CS219 | 1/3 | All three earlier runs finish in ≤200 GPU-hours **each** |

MLM selects 15% of positions for mask/random/keep corruption. The 3Di and CS219 heads predict all defined states. The distance head predicts a single symmetric Cα map per crop. The global log-distance target keeps its 64 Å cap. Predictions remain uncapped. Both long-range losses use the original distances.

| Distance term | Squared error | Eligible pairs |
|---|---|---|
| `distance_global` | (log(1 + predicted Å) − log(1 + min(true Å, 64)))² | Every confident pair with i < j |
| `distance_long` | (log(1 + predicted Å) − log(1 + true Å))² | Sequence separation ≥24 |
| `distance_long_linear` | (predicted Å − true Å)² / 256 | Sequence separation ≥24 |

For a true distance of 8 Å, predicting 100 Å incurs a larger global penalty than predicting 64 Å. For a true distance of 120 Å, the global target is 64 Å. Both long-range terms use 120 Å when the residues are at least 24 positions apart. All three terms reuse the same distance map. They average within a crop and then over eligible crops. A 16 Å miss contributes 1 to the linear loss, a 32 Å miss contributes 4, and an 80 Å miss contributes 25. Large errors keep growing without a cutoff.

**Why divide by 256?** In the v5 audit of eight real batches at initialization, the raw Å² gradient at the encoder output was about 252 times the typical individual gradient across the other five losses (median of within-batch ratios). Dividing by 16² put that ratio near 1. We freeze the same divisor for `joint` and `distance`. It adds one scalar multiplication and requires no extra backward pass during training. The logs show both `distance_long_mse_A2` (raw) and `distance_long_linear` (scaled). The balance can shift during training. Check validation MLM and the close-pair bias in step 5. [Gradient audit](EXPERIMENT.md#choosing-the-linear-loss-scale)

**Profile reliability.** For each alphabet, use the per-residue contributor count from `aa_support` or `three_di_support`. Zero or one contributor gets weight zero. Otherwise the weight is `(n - 1) / (n + 3)`. Support of 2, 5 and 17 gives weights 0.20, 0.50 and 0.80. Each head averages forward KL divergence in nats using the sum of its own weights across the global batch. When no eligible labels exist its term contributes zero, with the other coefficients unchanged. The relative weights give better-supported columns more say. They never remove a protein from the cohort. Whole-protein `n_members` and `n_matched` check the upper bounds on support.

The stored profiles are Henikoff-weighted probabilities with the representative included where usable. A well-supported column that is entirely leucine still teaches conservation. The pLDDT cutoff affects only geometry. Undefined 3Di (20), CS219 ANY (219), padding and unsupported profile entries are ignored independently. State zero is valid in both alphabets.

**The same backbone in every arm.** All runs instantiate the same 16-layer, 768-wide bidirectional Transformer, including all heads. Each layer has 12 full attention heads and a 3,072-wide feed-forward network, with pre-layer normalization, learned positions and a single residual stream. The control activates only the amino-acid classifier. The joint arm activates all objectives from the first update.

All arms make one pass over the same frozen training proteins, crops, batches and amino-acid masks. Slurm time limits govern checkpointing. Of 1,000 H100-hours, 20 cover calibration, up to 800 cover training across all arms, 120 cover evaluation and 60 remain for recovery. Step 7 produces the validation MLM curves, paired external benchmarks and optional GPU-hour table. [Experiment design and original repo review](EXPERIMENT.md)

**Upgrading to v8.** Start with fresh pool, screen, calibration, production and run directories. You can reuse verified base Parquet downloads. The new pool stores join keys for all splits. Supplying `--profiles` to both cohort commands enables v8. The older six-term v7 experiment remains available by omitting the companion download and both profile arguments, using separate paths. A v7 calibration or checkpoint cannot seed a v8 run. Use the original pack to resume earlier jobs.

## 1. Prepare the external tests and candidate pool on CPU

Use Python 3.12, curl, a recent MMseqs2 on PATH and local SSD or shared scratch. The pinned [build manifest](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/blob/c64a42115b909f2b8b100c0d8c72cdf97f54c886/build/manifest.json) lists 13,907,411 published rows in 157 verified shards (49.5 GB). Allow another 9 bytes per retained residue for each packed copy, plus indexes, full-length FASTA and MMseqs2 scratch. The dataset already includes both labels, coordinates and confidence.

```bash
git clone https://github.com/MichelNivard/RichPLM-Pilot.git
cd RichPLM-Pilot
python3.12 -m venv .venv-prep
source .venv-prep/bin/activate
python -m pip install -r requirements-prep.txt -r requirements-external.txt
mmseqs version

revision=c64a42115b909f2b8b100c0d8c72cdf97f54c886
work=$PWD/work/$revision-v8
catalog=$work/benchmarks
pool=$work/pool
profiles=$work/profiles
screen=$work/screen
cal=$work/calibration-pack
runs=$PWD/runs/$revision-v8
mkdir -p "$runs"
python benchmarks.py "$work/downloads" "$catalog"
python uniref.py "$PWD/work/parquet" "$pool" --revision "$revision"
python profiles.py "$profiles"
python screen.py "$pool" "$catalog" "$screen" --threads 8
python external.py sequence-baseline "$catalog" "$runs/ec-sequence.json" --threads 8
```

**Pin the profiles once.** `profiles.py` resolves the companion commit once, records it in `revision.txt` and reuses it on restart. For an exact repeat, supply `--revision` with the recorded 40-character companion commit. This is a different repository from the base. The downloader verifies checksums and skips shards certified to have no positions at depth ≥2 in either alphabet. Check the reported build status. A snapshot marked `building` supplies partial supervision. Choose a fresh directory to include later uploads. An existing local companion snapshot or verified reordered export with `build/manifest.json` and `data/` can also be used directly.

**Disk budget.** Allow 44 bytes per retained protein for join keys in the pool. For each selected pack, add 16 bytes per protein for pointers and 24 bytes per cropped residue for each profile track with any usable label in that crop. The maximum extra payload is 48 GB per billion residues. Only calibration and production packs receive these tracks. The companion Parquet cache stays on the preparation machine.

**To use a larger upload**, use one 40-character dataset commit for the entire experiment. The loader reads only verified shards listed by that commit, checks their SHA-256 and row counts, and ignores audit tables and pending uploads. Rerun an interrupted preparation command to reuse cached downloads. To include a later upload, change `revision` before setting the paths and repeat from step 1 with fresh outputs. There is no 15M ceiling. The maximum is the entire eligible, screened training split available at that revision. For a small wiring check use `--max-shards 1` on both download commands with fresh paths. Limited shards are unsuitable for estimating population coverage.

The source publishes a single collection. We deduplicate full sequences, exclude noncanonical chains and chains shorter than 30, and assign validation and test by stable full-sequence hash (about one in 10,000 each). Every track uses the same deterministic crop up to 512 residues. The external screen uses full chains. It excludes exact matches and MMseqs2 hits with ≥30% identity covering ≥80% of both chains against all four external test panels. Short shared domains can escape this screen. This screen checks representatives. Individual contributors to the precomputed profiles are unavailable for independent screening, so indirect homology to evaluation proteins remains possible.

## 2. Build the calibration pack

```bash
python cohort.py "$pool" "$screen" "$cal" --calibration-size 100000 --profiles "$profiles"
calgeo=$cal/geometry
```

The CPU join matches the original UniRef30 key, verifies the representative accession, full length and sequence SHA-256, then applies the exact base crop. The datasets can be in different orders. Check the printed coverage by split and alphabet. `eligible` counts residue positions with support ≥2, and `variable` counts those with multiple positive probability bins. The packer fails if an entire training profile task has no usable labels.

This chooses up to 100,000 eligible proteins in a seeded random order. The pack includes the CS219 track and a `geometry/` directory. Cα coordinates are centered and stored in float16. Both endpoints must have pLDDT ≥70 for a distance label. Crops with fewer than two confident residues still contribute sequence, 3Di and CS219 targets.

## 3. Find the batch size that fits and the batch size that runs fastest

On the cluster, load the site's CUDA-enabled PyTorch 2.5–2.x module or environment, then create the training venv with that Python. The commands below assume preparation and training share the same project directory. Workstation transfer instructions follow step 4.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt -r requirements-external.txt
account=YOUR_SLURM_ACCOUNT
unset LAYOUTS
bash submit.sh calibrate "$account" "$cal" "$calgeo" "$runs"
squeue -u "$USER"
```

To check initial gradient magnitudes on the CPU, optionally run `python check_scale.py "$cal" --padded-tokens 1024` in the training environment before submission. The joint calibration includes both profile losses and their data transfers. MLM reads no profile payloads.

This submits **only the four calibration jobs**. The single-GPU scan runs first. The three confirmation jobs can start independently after it succeeds. A fresh `$runs/calibrate` directory prevents a second submission from spending the budget again. Setting `LAYOUTS` explicitly opts into the older fixed-batch comparison.

| Job | H100s | Maximum wall minutes | Maximum GPU-minutes |
|---|---:|---:|---:|
| Scan joint training in eager and compiled modes | 1 | 210 | 210 |
| Confirm the selected batch on joint and MLM | 1 | 90 | 90 |
| Test scaling and confirm both arms | 2 | 130 | 260 |
| Test scaling and confirm both arms | 4 | 130 | 520 |
| **Total** | | | **1,080 (18 GPU-hours)** |

Two of the 20 H100-hours stay in reserve. Jobs exit when their trials finish. The launcher records job IDs, GPU counts and wall minutes in `$runs/calibrate/submissions.tsv`.

1. **Find what fits.** The joint arm tries 4,096, 8,192, 16,384, 32,768, 65,536 and 131,072 padded tokens **per GPU** in each mode. Each trial starts a fresh process. Two batches of real 512-residue crops stress memory, including a second update with AdamW state allocated. A CUDA out-of-memory error ends the search for larger batches in that mode. Other failures are reported separately.
2. **Find what runs fastest.** Each screening trial has a 15-minute slot. After the first ten steps, measure actual residues processed per second on the usual mix of lengths, excluding padding. Require at least 60 seconds of measurements and peak PyTorch reserved memory ≤90% of device capacity on every GPU. The margin leaves room for variation and memory used outside PyTorch. The largest tested batch is a lower bound on what fits if the scan never exhausts memory.
3. **Check scaling and confirm.** For each mode, the two- and four-GPU jobs test up to two safe sizes from the scan, including the size nearest to preserving the single-GPU global batch. For each GPU count, choose the smallest global batch reaching at least 95% of the best safe joint throughput per GPU. Repeat it separately for joint and MLM, allowing 44 minutes per arm on one GPU and 29 minutes per arm on two or four. All slots include startup. Calibration weights are discarded.

When all four jobs have finished, run the report.

```bash
python sweep.py report "$runs/calibrate"
```

The report shows the largest completed batch, largest batch with 10% memory headroom and fastest safe batch for each single-GPU mode. It also lists the confirmed pairs. Open `$runs/calibrate/trials.csv` for per-GPU and global batch sizes, throughput, peak memory, startup estimates and failed attempts. If a stage fails, check its own `trials.csv` and the trial's `train.log`. Step 4 requires all stages to finish and at least one configuration to pass on both arms. Check billed time before scheduling any retries.

**Training uses native PyTorch.** Both arms use CUDA BF16 autocast, fused AdamW, length buckets and DistributedDataParallel with NCCL for multi-GPU jobs. The compiled trials use [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) on the shared encoder. Heads, distance losses, distributed reductions and evaluation stay in eager mode. Use the same PyTorch and CUDA environment for calibration and production.

**Anvil wall time and billing.** The `ai` partition offers up to 48 hours per job on shared nodes containing four 80 GB H100s each. One H100 is a valid request. The launcher reserves six CPU cores and 48 GB host memory per GPU. Both arms are independent and can run concurrently. At the full 400 GPU-hours **per arm**, their overlapping training times would be:

| H100s per arm | GPUs in use if both run | Running time per arm at 400 GPU-hours | Reservations per arm at the 48 h limit |
|---:|---:|---:|---|
| 1 | 2 | 400 h (16 d 16 h) | 8 × 48 h + 16 h |
| 2 | 4 | 200 h (8 d 8 h) | 4 × 48 h + 8 h |
| 4 | 8 | 100 h (4 d 4 h) | 2 × 48 h + 4 h |

These times exclude queue waits. Larger requests may wait longer and can process fewer residues per billed GPU-hour. A two-GPU job per arm uses four GPUs across the experiment when both run. Slurm chooses their placement. ACCESS reported a 91.1-hour average wait across the partition for the 30 days through 8 December 2026. That mix of jobs gives no layout-specific queue guarantee. Check current scheduling estimates for your jobs and set a queue-delay assumption in step 4. [ACCESS queue and wait trends](https://support.access-ci.org/documentation/resources/anvil-ai) · [Purdue Anvil partitions and GPU accounting](https://docs.rcac.purdue.edu/userguides/anvil/jobs/) · [Purdue single-GPU example](https://rcac-docs.s3-hosted.rcac.purdue.edu/assets/pdfs/lifesciences/RCAC-slurm-quick-reference.pdf)

```bash
squeue --start -u "$USER"
sacct -X -j JOBID --format=JobID,Account,Partition,State,Elapsed,ReqTRES%60,AllocTRES%60
mybalance
```

## 4. Freeze the largest shared one-pass cohort that the measured rates support

Run this on the preparation machine after all requested calibration jobs complete.

```bash
source .venv-prep/bin/activate
pack=$work/production-pack
geo=$pack/geometry
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate" --profiles "$profiles"
python - "$pack" "$geo" <<'PYCODE'
import json, sys
from pathlib import Path
pack, geo = [json.loads((Path(p) / "manifest.json").read_text()) for p in sys.argv[1:]]
print("Frozen training split", pack["splits"]["train"])
print("Selection and calibration", pack["selection"])
print("Actual coordinate coverage", geo["coverage"])
print("Profile coverage", pack.get("profiles", {}).get("coverage"))
PYCODE
```

For each confirmed configuration, the planner takes the **slower arm's nonpadding residues per GPU-second**. It selects the smallest global batch within 5% of the best rate, breaking ties by shorter projected calendar time. This preserves more optimizer updates when larger batches give little extra speed. With `--wall-days`, it first keeps the configurations that fit the largest shared cohort before the deadline.

For the chosen configuration, each arm has a 400 GPU-hour ceiling. The planner reserves the observed startup overhead for each segment and discounts steady throughput by 10%. The smaller residue budget determines how many proteins fit in one pass, up to the whole eligible pool. All arms inherit the same frozen rows, global batch, GPU count and compilation setting.

Check `$pack/calibration.csv` for the two selected rows and projected cost of processing the full eligible pool. The production `manifest.json` records the selected cohort, exact number of optimizer updates per pass, rates and projected hours for each confirmed alternative. Projections exclude evaluation.

**If you have a deadline**, use this command *in place of* the first `cohort.py` production command above. The example allows 14 calendar days from training submission and assumes 12 hours in queue before each segment on the critical path. Substitute estimates from your allocation. Calibration, CPU staging, optional runs and downstream evaluation take additional time. The assumed wait is a scenario input. Slurm controls the actual start times.

```bash
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate" --profiles "$profiles" \
    --wall-days 14 --queue-hours-per-job 12 --chunk-hours 48
```

The planner accounts for each queue entry and can reduce the cohort equally for both arms if the deadline binds. Use `--chunk-hours 24` if shorter requests get better backfill on your allocation. The launcher reads the chosen segment length and GPU count from the manifest. For a sensitivity analysis use a fresh output directory for each candidate plan.

**Preparing on a workstation.** Use the same code revision on both machines. Transfer the calibration pack including its geometry before step 3. Return the sweep records and throughput logs to the workstation. Transfer the finished production pack, external catalog and EC baseline before step 5. Only the preparation machine needs the candidate pool and Parquet cache. Example commands from the workstation, after replacing the destination:

```bash
server=USER@CLUSTER
project=/path/to/shared/RichPLM-Pilot
ssh "$server" "mkdir -p '$project/work/$revision-v8' '$project/runs/$revision-v8'"
git archive HEAD | ssh "$server" "tar -x -C '$project'"
rsync -a --partial --exclude=identity.sqlite "$cal" "$server:$project/work/$revision-v8/"
# After calibration on the server:
rsync -a --include='*/' --include=sweep.json --include=done.json --include=trials.csv --include=submissions.tsv --include=layouts.txt --include=calibration.json --include=steps.jsonl --exclude='*' "$server:$project/runs/$revision-v8/calibrate/" "$runs/calibrate/"
# After step 4 on the workstation:
rsync -a --partial --exclude=identity.sqlite "$pack" "$catalog" "$server:$project/work/$revision-v8/"
rsync -a "$runs/ec-sequence.json" "$server:$project/runs/$revision-v8/"
```

In a new server shell, set the same `revision` and Slurm `account` as above, then restore the paths from the project root.

```bash
work=$PWD/work/$revision-v8
runs=$PWD/runs/$revision-v8
catalog=$work/benchmarks
cal=$work/calibration-pack
calgeo=$cal/geometry
pack=$work/production-pack
geo=$pack/geometry
```

## 5. Train and evaluate the matched arms

```bash
source .venv/bin/activate
export TRAIN_PASSES=1
bash submit.sh train "$account" "$pack" "$geo" "$runs"
# Optional. Keep this foreground monitor running in a persistent shell.
bash submit.sh follow "$account" "$pack" "$geo" "$runs"
```

`train` submits the primary pair. `follow` checks Slurm every five minutes from the submission host and requests no GPU while waiting. Run it once after submission to enable both conditional arms. If the shell disconnects, restart `follow`. For a single decision, use `bash submit.sh extend "$account" "$pack" "$geo" "$runs"` after the primary pair and again after `distance`.

The monitor waits for the registered jobs to settle, verifies the final checkpoints against the production manifest, and sums elapsed seconds × allocated GPUs from `sacct`, including failed attempts recorded in the ledgers. For example, 50 hours on four GPUs counts as 200 GPU-hours. A missing accounting row blocks submission. Resolve failed or incomplete runs before restarting the monitor. The decision records are saved in `$runs/accounting-*.psv`. Training can spend at most 400 GPU-hours each on the two primary arms. If both finish within 200 each, `distance` can use up to 400. If it also finishes within 200, `tokens` can use up to 200. A slower run never triggers a shorter training pass for another arm.

Once the selected training chains have finished, submit each evaluation stage once. The launcher includes every completed optional arm.

```bash
bash submit.sh valid "$account" "$pack" "$geo" "$runs"
# After validation completes
for arm in joint distance tokens; do
    if [[ -f "$runs/train/$arm/final.pt" ]]; then
        python compare.py "$runs/valid/mlm" "$runs/valid/$arm"
    fi
done
# Once the analysis is fixed
bash submit.sh test "$account" "$pack" "$geo" "$runs"
# After the test jobs finish
for arm in joint distance tokens; do
    if [[ -f "$runs/train/$arm/final.pt" ]]; then
        python compare.py "$runs/test/mlm" "$runs/test/$arm"
    fi
done
```

**Check for shrinkage.** Open `$runs/valid/joint/distance_calibration.csv`. For confident pairs at sequence separation ≥24, compare `true_mean_A`, `predicted_mean_A`, `bias_A`, MAE and RMSE in Å. Positive bias below 8 Å means close pairs are predicted too far apart. Negative bias above 64 Å means distant pairs are predicted too close. The report uses uncapped predictions and targets throughout, including the ≥64 Å bin. Use `trained` for the native head of `joint` and `distance`, and `probe` for an identical fresh frozen-encoder probe across all arms. These diagnostics pool pairs and give longer chains more weight. The training loss averages by protein.

Each arm has a separate checkpoint chain. Within an arm, each segment depends on successful completion of the preceding segment. It checkpoints five minutes before the requested limit and resumes at the next minibatch. The final reservation is shortened to keep the sum within the GPU-hour ceiling. Jobs exit when `final.pt` is present. Each comparison checks the final training position against MLM. Compare these counts with the production manifest before interpreting performance.

On two or four GPUs, PyTorch distributes complete proteins from one logical minibatch across processes on one node. Each optimizer step uses the original global batch, mask and learning-rate schedule. The gradients for each loss use its global count of labeled residues or eligible proteins. Checkpoints include every rank's random-number state. Internal and external evaluation jobs each request one GPU.

The per-arm file `$runs/train/ARM/submissions.tsv` lists job IDs, GPU counts and wall minutes. A failed segment blocks its successors. Check its Slurm log, `latest.pt` and billed hours before recovery. If production finishes early you can cancel the remaining pending segments belonging to that arm. Slurm will otherwise start them and the launcher exits immediately. The allocation report compares the two arms on validation masked-AA loss. The long-range contact probe at L/5 remains the structural endpoint.

**Does the AA head learn more than copying?** In `$runs/valid/joint/summary.json`, see `native_profiles.aa_visible`. On unselected visible sites the target alternative mass is one minus the profile probability on the representative amino acid. Compare the model's weighted mean absolute error (`model_mae`) with always predicting zero alternative mass (`copy_mae`). Lower is better. Also check the signed difference between predicted and true mean alternative mass. The two `kl_nats` fields score the full 20-state distributions at all eligible positions. A missing diagnostic means the held-out split had no support for it. These are joint-head diagnostics. The matched validation curves still use only MLM.

**Reading the auxiliary results.** Training logs record `aa_profile` and `three_di_profile` KL, each with `_labels` and `_weight` counts, plus `cs219` and `cs219_labels` alongside `3di` and `3di_labels`. Internal evaluation fits fresh linear 3Di and CS219 probes to each frozen encoder. The per-arm `summary.json` reports macro accuracies, a global majority baseline, an amino-acid lookup fitted on training labels and the gain over that lookup for each alphabet. `compare.py` reports paired intervals for the probes. On a first-shard diagnostic, amino-acid identity alone predicted the CS219 state with 69.3% mean per-protein accuracy. The gain over that baseline helps assess what context adds. [Diagnostic details](EXPERIMENT.md#verification-on-uniref30afdb)

The allocation curves compare only validation MLM loss.

## 6. Run external validation

With training complete and the CPU sequence baseline in place, run the following from the project root. Each arm gets two internal jobs and four external tasks. The primary pair gets eight hours per job (96 GPU-hours together). Each completed optional arm gets two hours per job (12 GPU-hours each). Each external array runs up to two tasks concurrently. These are reservation limits. Check actual time and remaining budget before retrying a timed-out task.

```bash
export CATALOG="$catalog"
bash submit.sh external "$account" "$pack" "$geo" "$runs"
# After the arrays finish, run step 7.
```

| Task | Readout |
|---|---|
| ProteinGym single substitutions | Within-assay Spearman correlation with experimental measurements. Aggregate by protein within functional category, then average categories. Paired intervals resample proteins. Report full context, one-window and multi-window cases separately, plus full-context activity assays. |
| CLEAN New-392 enzyme function | Cosine nearest reference in frozen embedding space. Score shared exact EC and three-level EC labels and compare to the closest aligned sequence. Report by closest-reference identity and length. |
| DeepLoc 2.0 localization | Fit eight prespecified one-vs-rest logistic classifiers on the published training set and score the shared HPA compartments by macro and class-specific average precision. |
| TAPE remote homology | Rank training fold centroids by cosine similarity. Report top-1 and top-5 fold accuracy separately for the family, superfamily and fold holdouts. |

**ProteinGym coverage.** The catalog audits all 217 published substitution assays and all 696,311 measured single substitutions. Its scoring panel contains 145 human, other eukaryotic and selected microbial assays. It excludes viral, selected host-interaction and other out-of-panel assays. The full-context panel contains 113 assays and 271,730 measurements, including 23 activity assays. Another 20 assays use a single window covering all assayed sites, and 12 use multiple windows. Both arms use identical wild-type context. Each masked position is evaluated once per sequence/window within an arm and supplies all measured alternatives. The saved results are aggregate assay correlations. `assays.tsv` gives the eligibility decision and length for every assay.

**Embedding coverage.** Training and test proteins with noncanonical residues are counted separately in the catalog manifest. The canonical EC test set has 391 proteins, the HPA test set has 1,717, and TAPE has 718 fold-holdout examples. Exact copies of a task's test sequences are removed from its labelled reference set. Longer proteins are tiled with overlapping context and each residue is counted once when pooling. Full-context and windowed results are reported separately. Embeddings are cached by checkpoint and catalog. Completed blocks survive interruption. H100 inference uses bfloat16 weights, and CPU inference uses float32. These readouts measure transfer to held-out labels. A gain in experimental stability can still reflect better learned structure.

## 7. Build the allocation report

During production training, each arm evaluates the entire validation split at initialization, 1%, 2% and every 5% of the planned residue exposure through 100%. Each measurement uses the first completed minibatch at or beyond the threshold and records its actual exposure. Both arms use the same held-out proteins, the same selected residues and the same mask/random/keep substitutions at every point. Only the sequence head runs, in evaluation mode on one GPU. The throughput calibration skips these checks. Checkpoint resumes retain the validation history and discard observations ahead of the restored model.

```bash
# During training, after both arms have recorded at least one measurement:
python allocation_report.py "$runs" --curves-only
# After both arms and all four external evaluations finish:
python allocation_report.py "$runs"
```

Open `$runs/allocation-report/report.md`. Its first figure plots validation masked-AA negative log likelihood against the actual number of training residues seen per arm. The second panel shows joint minus sequence-only loss with a pointwise paired 95% interval. A negative value favours joint training. The denominator is all selected validation residues. Protein-level resampling preserves within-chain dependence. With a single training seed the intervals describe held-out protein sampling variability.

| File in `allocation-report/` | Use in the request |
|---|---|
| `validation_loss.pdf` and `validation_loss.png` | Vector figure for the proposal and raster copy for slides |
| `validation_loss.csv` | Both losses, paired difference and interval, training exposures, validation protein and selected-token counts at each point |
| `external_results.csv` | Both final scores, joint-minus-sequence-only difference, paired interval and scorable counts by benchmark and group |
| `dms_paired.json`, `ec_paired.json`, `loc_paired.json`, `tape_paired.json` | Full scored-panel breakdown, including localization classes and length/context strata |

The interim report goes to `$runs/allocation-curves/` and includes shared exposures available so far. Curves use validation data only. Training losses in `steps.jsonl` remain useful to diagnose optimization. A completed run from an earlier revision with final `valid/` evaluations can produce the final validation point; historical intermediate weights are needed to reconstruct a trajectory.

To include actual training GPU-hours, export Slurm accounting after the training jobs have ended, including cancelling any unused pending continuation jobs. The report uses elapsed time and allocated GPU count for the job IDs in both training ledgers. Queue waits, calibration and separately submitted evaluation jobs are outside the training totals.

```bash
ids=$(cut -f1 "$runs"/train/*/submissions.tsv | paste -sd, -)
sacct -XP --duplicates -j "$ids" --format=JobIDRaw,ElapsedRaw,AllocTRES%180,State > "$runs/training-accounting.psv"
for arm in joint distance tokens; do
    if [[ -f "$runs/train/$arm/final.pt" ]]; then
        python allocation_report.py "$runs" --arm "$arm" --sacct-file "$runs/training-accounting.psv"
    fi
done
```

Optional reports go to `allocation-report-distance/` and `allocation-report-tokens/`. Each uses the same MLM reference. You can also use `--arm distance` or `--arm tokens` with `--curves-only`.

**Offline checks.** With both requirement sets, `requirements-external.txt` and MMseqs2 installed, run `python smoke_profiles.py`, `python smoke_sweep.py`, `python smoke_v5.py`, `python smoke.py`, `python smoke_external.py` and `python smoke_parallel.py`. The external test uses a small fixture and explicitly simulated throughput to exercise holdout screening, cohort sizing and all four comparisons.

## Data attribution

The [profile dataset card](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) describes the alignment projection, Henikoff weights, quantization and CC BY-SA 4.0 attribution. The [UniRef30–AFDB dataset card](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) lists CC BY-SA 4.0, source licences, citations and the precision of the Foldcomp-derived coordinates and confidence scores. Cite UniClust/UniRef30, HH-suite, AlphaFold DB, Foldcomp and Foldseek. [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)

For historical runs, `prepare.py` and `pack.py` retain the [ProstT5 paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) and [coordinate deposit](https://zenodo.org/records/14361626) workflow. Those packs use their original four-loss protocol for new runs. Earlier checkpoints retain their recorded objective on resume.

External evaluations use [ProteinGym v1.3](https://zenodo.org/records/15293562), [CLEAN](https://github.com/tttianhao/CLEAN), [DeepLoc 2.0](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) and [TAPE](https://github.com/songlab-cal/tape). The pipeline downloads data from their publishers and records digests. Cite the corresponding datasets when reporting results.
