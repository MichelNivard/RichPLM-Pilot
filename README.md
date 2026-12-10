# RichPLM Pilot

Does a protein language model learn more about structure when it has to predict structure from its very first update? Train two 114M-parameter encoders from the same random initialization. Both see the same amino-acid sequences and predict the same masked residues. The joint model also predicts the Foldseek 3Di state at every labeled residue and a Cα distance for every confident residue pair in each available structure. At inference, both models take an amino-acid sequence alone.

**What is the joint model optimizing?** Each update takes the arithmetic mean of four losses. Masked amino-acid prediction, 3Di prediction at all labeled positions, distance error over all confident residue pairs, and distance error over confident pairs at sequence separation ≥24 each receive a coefficient of ¼. The two distance terms use the same predicted map. Sequence neighbours contribute to the global term and long-range pairs contribute to both. The sequence-only control uses masked-AA loss alone.

**Can the model see the amino acid when it predicts 3Di?** Yes. The amino acid is an observed predictor at deployment. The 3Di label describes its interaction with a neighbour in the folded structure and only enters the loss. One shared forward pass uses ordinary MLM corruption on 15% of amino-acid positions. The 3Di head scores every labeled position, including those with a visible amino acid. Keeping the native identity hidden at positions replaced by MLM protects the AA task. On clean held-out sequences, we also report how well the most frequent training-set 3Di state for each amino-acid type predicts the label, alongside guessing the same majority state everywhere. The gain above this simple lookup shows how much the probe adds beyond residue identity alone. [Foldseek structural alphabet](https://www.nature.com/articles/s41587-023-01773-0)

**Why defer multiple sequence alignments (MSAs)?** The original proposal also trains on evolutionary profiles. Computing a position-specific scoring matrix (PSSM) from a finished alignment is relatively cheap. Searching for homologues and building alignments for millions of proteins is the expensive preparation step. This pilot uses published 3Di tokens and AlphaFold coordinates, so a CPU workstation can prepare the supervision without running a structure predictor or an MSA search. With the full allocation, we can add MSA-derived profiles and coevolution targets and measure what they contribute beyond structure. [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md)

**What counts as equal training?** The recipe below gives each arm one complete pass over the same training split. Every retained protein appears exactly once per arm, with the same crop, batch order and amino-acid mask. Slurm time limits govern checkpointing. The two jobs may use different GPU-hours. The allocation is 1,000 H100-hours, with ceilings of 400 per training arm and 200 shared across calibration, evaluation and recovery. [Experiment design, alternative datasets and original repo review](EXPERIMENT.md)

**Outputs for an allocation request.** The pipeline produces a held-out masked-AA learning curve for both models, a paired table of external benchmark scores and an optional training GPU-hour table. Step 7 builds the figures and the report on CPU.

## 1. Prepare the external tests and candidate pool on CPU

Use Python 3.12, curl, a recent MMseqs2 on PATH, and a shared project directory or a workstation SSD. Start with roughly 250–300 GB free for a 15M pool and plan additional temporary space for the MMseqs2 search. Local disk use depends on the selected cohort and search settings. Coordinate preparation uses previously predicted structures. Sequence-similarity screening uses CPU and does not build MSAs.

```bash
git clone https://github.com/MichelNivard/RichPLM-Pilot.git
cd RichPLM-Pilot
python3.12 -m venv .venv-prep
source .venv-prep/bin/activate
python -m pip install -r requirements-prep.txt -r requirements-external.txt
mmseqs version

work=$PWD/work
catalog=$work/benchmarks
pool=$work/pool-15000000
screen=$work/screen
cal=$work/calibration-pack
runs=$PWD/runs/adaptive
mkdir -p "$runs"
python benchmarks.py "$work/downloads" "$catalog"
python prepare.py "$work" --cap 15000000 --tokens-only --screen-fasta
python screen.py "$pool" "$catalog" "$screen" --threads 8
python external.py sequence-baseline "$catalog" "$runs/ec-sequence.json" --threads 8
```

The catalog pins seven input files by checksum. The pool samples across all ProstT5 training shards, deduplicates full chains and preserves the published validation and test splits. Its 15M staging cap includes those holdouts. External test proteins from all four evaluations are reserved together. The screen removes exact full-chain matches and MMseqs2 hits with ≥30% identity covering ≥80% of both chains. Its manifest records excluded counts. Short shared domains can escape this whole-chain screen. Reference proteins used to fit a downstream probe are a separate set from the external test proteins.

## 2. Build a representative calibration sample and attach coordinates

```bash
python cohort.py "$pool" "$screen" "$cal" --calibration-size 100000
python prepare.py "$work" --pack "$cal"
calgeo=$work/geometry-calibration-pack-1-v2
```

This chooses the first 100,000 eligible proteins in a seeded random ordering of the pool. Training uses at most one fixed 512-residue crop per protein. The CPU join tries every source structure, matches full sequence identity and keeps finite Cα positions with pLDDT ≥70. Only selected matches need coordinate decoding. A crop with two confident residues can contribute geometry. Unmatched proteins still contribute AA and 3Di labels. The geometry manifest reports matched proteins in each split. The archive, extracted coordinate database and candidate token pack are reused when preparing the production cohort.

## 3. Measure throughput on the H100s

On the cluster, load the site's CUDA-enabled PyTorch 2.5–2.x module or environment, then create the training venv with that Python. The commands below assume preparation and training share the same project directory. Workstation transfer instructions follow step 4.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt -r requirements-external.txt
account=YOUR_SLURM_ACCOUNT
export PADDED_TOKENS=8192 DISTANCE_MODE=full TRAIN_PASSES=1
bash submit.sh calibrate "$account" "$cal" "$calgeo" "$runs"
squeue -u "$USER"
```

Calibration spends at most **20 H100-hours across both arms and all GPU counts**. The default tests 1, 2 and 4 H100s per arm on a single node. Each arm gets 200, 100 and 50 wall minutes respectively. The final five minutes of each reservation are available for checkpointing. All six jobs use the same calibration sample, the same global batch of 8,192 padded tokens and the production architecture. Each writes its measured **aggregate** nonpadding residues per second. Production starts afresh. Calibrations from the earlier masked-3Di objective need to be rerun. Set `LAYOUTS="1 2"` before submission to compare only those layouts, or `LAYOUTS=1` for the original two ten-hour jobs. Use a fresh calibration directory for each comparison.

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

Run this on the preparation machine after both calibration jobs complete.

```bash
source .venv-prep/bin/activate
pack=$work/production-pack
geo=$work/geometry-production-pack-1-v2
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate"
python prepare.py "$work" --pack "$pack"
python - "$pack" "$geo" <<'PYCODE'
import json, sys
from pathlib import Path
pack, geo = [json.loads((Path(p) / "manifest.json").read_text()) for p in sys.argv[1:]]
print("Frozen training split", pack["splits"]["train"])
print("Selection and calibration", pack["selection"])
print("Actual coordinate coverage", geo["coverage"])
PYCODE
```

By default the planner selects the layout that fits the most distinct proteins under 400 GPU-hours per arm. If two layouts cover the same corpus it chooses the shorter projected calendar time. Each layout uses the slower arm's measured aggregate throughput, divided by its GPU count to get throughput per billed GPU-hour, with 10% headroom. It walks the same random order and sums actual cropped lengths. Both arms then read the same frozen manifest once. The manifest includes protein and residue counts, row hashes, the chosen GPU count and the wall time and GPU-hours for every alternative.

**If you have a deadline**, use this command *in place of* the first `cohort.py` production command above. The example allows 14 calendar days from training submission and assumes 12 hours in queue before each segment on the critical path. Substitute estimates from your allocation. Calibration, CPU staging and downstream evaluation take additional time. The assumed wait is a scenario input. Slurm controls the actual start times.

```bash
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate" \
    --wall-days 14 --queue-hours-per-job 12 --chunk-hours 48
```

The planner accounts for each queue entry and can reduce the cohort equally for both arms if the deadline binds. Use `--chunk-hours 24` if shorter requests get better backfill on your allocation. The launcher reads the chosen segment length and GPU count from the manifest. For a sensitivity analysis use a fresh output directory for each candidate plan.

**Preparing on a workstation.** Use the same code revision on both machines. Transfer the calibration pack and geometry before step 3. Return the calibration layout list and each job’s completion record and throughput log to the workstation. Transfer the finished production pack, geometry, external catalog and EC baseline before step 5. The training server needs neither the candidate FASTA nor the original coordinate archive. Example commands from the workstation, after replacing the destination:

```bash
server=USER@CLUSTER
project=/path/to/shared/RichPLM-Pilot
ssh "$server" "mkdir -p '$project/work' '$project/runs/adaptive'"
git archive HEAD | ssh "$server" "tar -x -C '$project'"
rsync -a --partial --exclude=identity.sqlite "$cal" "$calgeo" "$server:$project/work/"
# After calibration on the server:
rsync -a --include='*/' --include=layouts.txt --include=calibration.json --include=steps.jsonl --exclude='*' "$server:$project/runs/adaptive/calibrate/" "$runs/calibrate/"
# After step 4 on the workstation:
rsync -a --partial --exclude=identity.sqlite "$pack" "$geo" "$catalog" "$server:$project/work/"
rsync -a "$runs/ec-sequence.json" "$server:$project/runs/adaptive/"
```

In a new server shell, set `work=$PWD/work`, `cal=$work/calibration-pack`, `calgeo=$work/geometry-calibration-pack-1-v2`, `pack=$work/production-pack`, `geo=$work/geometry-production-pack-1-v2`, `catalog=$work/benchmarks` and `runs=$PWD/runs/adaptive` from the project root.

## 5. Train and evaluate the matched arms

```bash
source .venv/bin/activate
export PADDED_TOKENS=8192 DISTANCE_MODE=full TRAIN_PASSES=1
bash submit.sh train "$account" "$pack" "$geo" "$runs"
# Once both final checkpoints exist:
bash submit.sh valid "$account" "$pack" "$geo" "$runs"
# After both validation jobs finish:
python compare.py "$runs/valid/mlm" "$runs/valid/joint"
# Once the analysis is fixed:
bash submit.sh test "$account" "$pack" "$geo" "$runs"
# After both test jobs finish:
python compare.py "$runs/test/mlm" "$runs/test/joint"
```

The launcher submits separate checkpoint chains for the two arms. Within an arm, each segment depends on successful completion of the preceding segment. It checkpoints five minutes before the requested limit and resumes at the next minibatch. The final reservation is shortened to keep the sum within the GPU-hour ceiling. Jobs exit when `final.pt` is present. Both comparisons check the final training position against the matched arm. Compare these counts with the production manifest before interpreting performance.

On two or four GPUs, PyTorch distributes complete proteins from one logical minibatch across processes on one node. Each optimizer step uses the original global batch, mask and learning-rate schedule. The gradients for each loss use its global count of labeled residues or eligible proteins. Checkpoints include every rank's random-number state. Internal and external evaluation jobs each request one GPU.

The per-arm file `runs/adaptive/train/ARM/submissions.tsv` lists job IDs, GPU counts and wall minutes. A failed segment blocks its successors. Check its Slurm log, `latest.pt` and billed hours before recovery. If production finishes early you can cancel the remaining pending segments belonging to that arm. Slurm will otherwise start them and the launcher exits immediately. The allocation report compares the two arms on validation masked-AA loss. The long-range contact probe at L/5 remains the structural endpoint.

## 6. Run external validation

With both final checkpoints and the CPU sequence baseline in place, submit the eight arm/task combinations from the project root. Each requests up to eight hours. At most two run concurrently. All four tasks fit within the 120-hour evaluation envelope at the initial requested wall times, including the four eight-hour internal validation/test reservations. Use site accounting before resubmitting interrupted tasks.

```bash
export CATALOG="$catalog" PACK="$pack" RUNS="$runs"
sbatch -A "$account" --output="$runs/external-%A_%a.log" external.sbatch
# After all eight jobs finish, run step 7.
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
ids=$(cut -f1 "$runs/train/mlm/submissions.tsv" "$runs/train/joint/submissions.tsv" | paste -sd, -)
sacct -XP -j "$ids" --format=JobIDRaw,ElapsedRaw,AllocTRES%180,State > "$runs/training-accounting.psv"
python allocation_report.py "$runs" --sacct-file "$runs/training-accounting.psv"
```

**Offline checks.** With both requirement sets, `requirements-external.txt` and MMseqs2 installed, run `python smoke.py`, `python smoke_external.py` and `python smoke_parallel.py`. The external test uses a small fixture and explicitly simulated throughput to exercise holdout screening, cohort sizing and all four comparisons.

## Data attribution

Cite ProstT5, Foldseek, Foldcomp and AlphaFold DB. The paired-token data card lists MIT and the coordinate deposit lists CC BY 4.0. [Paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) · [Coordinate deposit](https://zenodo.org/records/14361626) · [Foldcomp](https://github.com/steineggerlab/foldcomp) · [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)

External evaluations use [ProteinGym v1.3](https://zenodo.org/records/15293562), [CLEAN](https://github.com/tttianhao/CLEAN), [DeepLoc 2.0](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) and [TAPE](https://github.com/songlab-cal/tape). The pipeline downloads data from their publishers and records digests. Cite the corresponding datasets when reporting results.
