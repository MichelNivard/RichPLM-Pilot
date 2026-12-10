# RichPLM Pilot

Does a protein language model learn more about structure when it has to predict structure from its very first update? Train two 114M-parameter encoders from the same random initialization. Both see the same amino-acid sequences and predict the same masked residues. The joint model also predicts the withheld Foldseek 3Di state at those positions and a Cα distance for every confident residue pair in each available structure. At inference, both models take an amino-acid sequence alone.

**What is the joint model optimizing?** Each update takes the arithmetic mean of four losses. Masked amino-acid prediction, masked 3Di prediction, distance error over all confident residue pairs, and distance error over confident pairs at sequence separation ≥24 each receive a coefficient of ¼. The two distance terms use the same predicted map. Sequence neighbours contribute to the global term and long-range pairs contribute to both. The sequence-only control uses masked-AA loss alone.

**Why defer multiple sequence alignments (MSAs)?** The original proposal also trains on evolutionary profiles. Computing a position-specific scoring matrix (PSSM) from a finished alignment is relatively cheap. Searching for homologues and building alignments for millions of proteins is the expensive preparation step. This pilot uses published 3Di tokens and AlphaFold coordinates, so a CPU workstation can prepare the supervision without running a structure predictor or an MSA search. With the full allocation, we can add MSA-derived profiles and coevolution targets and measure what they contribute beyond structure. [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md)

**What counts as equal training?** The recipe below gives each arm one complete pass over the same training split. Every retained protein appears exactly once per arm, with the same crop, batch order and amino-acid mask. Slurm time limits govern checkpointing. The two jobs may use different GPU-hours. The allocation is 1,000 H100-hours, with ceilings of 400 per training arm and 200 shared across calibration, evaluation and recovery. [Experiment design, alternative datasets and original repo review](EXPERIMENT.md)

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

The pair requests up to **20 H100-hours** in total. Each arm gets one 10-hour reservation and checkpoints after 580 minutes of active time. Calibration uses the production architecture, batch shapes, data loader and distance objectives. Both completed jobs write a small `calibration.json` and `steps.jsonl`. Production initializes afresh. Set the GPU resources and partition in both Slurm scripts if using another site.

**Why one H100 per arm on Anvil?** Each AI node has four 80 GB H100s. Purdue documents shared GPU nodes and gives an `ai` example requesting one GPU. Both pilot scripts use `--partition=ai --nodes=1 --gpus-per-node=1`, six CPU cores and 48 GB of host RAM. This fits Purdue's one-GPU-hour accounting tier. A ten-hour calibration job on one GPU uses approximately ten Anvil AI service units. The two arms can run concurrently wherever Slurm places them. [ACCESS Anvil AI resource](https://support.access-ci.org/documentation/resources/anvil-ai) · [Purdue Anvil SU accounting](https://docs.rcac.purdue.edu/userguides/anvil/jobs/#gpu-nodes) · [Purdue one-GPU Slurm example](https://rcac-docs.s3-hosted.rcac.purdue.edu/assets/pdfs/lifesciences/RCAC-slurm-quick-reference.pdf)

Use the first calibration job ID printed by `sbatch` to check the allocated resources and elapsed time. The allocation row should show `gres/gpu=1` under `AllocTRES`. `mybalance` reports the allocation balance.

```bash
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

The residue budget is `floor(400 × 3600 × 0.90 × slower_arm_residues_per_second)`. The rates combine logged interval times after warm-up. Selection takes the longest prefix of the seeded protein order whose **actual total cropped length** fits the budget and the 15M ceiling. This maximizes the one-pass cohort along a prespecified random ordering without favouring short proteins. The manifest records both rates and the exact selected rows, protein count, residue count and input hashes. At mean retained length 220, 1,000 residues/s permits about 5.9M proteins; 2,000 permits about 11.8M; around 2,550 reaches the 15M ceiling if enough eligible proteins are available. These are illustrative rates. Use a fresh output directory for a new selection.

**Preparing on a workstation.** Use the same code revision on both machines. Transfer the calibration pack and geometry before step 3. Return only the two completion records and logs to the workstation. Transfer the finished production pack, geometry, external catalog and EC baseline before step 5. The training server needs neither the candidate FASTA nor the original coordinate archive. Example commands from the workstation, after replacing the destination:

```bash
server=USER@CLUSTER
project=/path/to/shared/RichPLM-Pilot
ssh "$server" "mkdir -p '$project/work' '$project/runs/adaptive'"
git archive HEAD | ssh "$server" "tar -x -C '$project'"
rsync -a --partial --exclude=identity.sqlite "$cal" "$calgeo" "$server:$project/work/"
# After calibration on the server:
rsync -a --include='*/' --include=calibration.json --include=steps.jsonl --exclude='*' "$server:$project/runs/adaptive/calibrate/" "$runs/calibrate/"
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

Each arm gets a serial Slurm array of up to 33 × 12 hours on one H100. Tasks resume from `latest.pt` and finish when `final.pt` exists. The training comparison checks the final positions and prints matched protein and residue counts. Each should match the production manifest. The primary internal readout is the paired difference in long-range contact precision at L/5. Check billed hours with `sacct` before any additional submission.

## 6. Run external validation

With both final checkpoints and the CPU sequence baseline in place, submit the eight arm/task combinations from the project root. Each requests up to eight hours. At most two run concurrently. All four tasks fit within the 120-hour evaluation envelope at the initial requested wall times, including the four eight-hour internal validation/test reservations. Use site accounting before resubmitting interrupted tasks.

```bash
export CATALOG="$catalog" PACK="$pack" RUNS="$runs"
sbatch -A "$account" --output="$runs/external-%A_%a.log" external.sbatch
# After both jobs for each task finish:
for task in dms ec loc tape; do
    python external.py compare "$task" "$runs/external/$task/mlm" "$runs/external/$task/joint" > "$runs/external/$task/paired.json"
done
```

| Task | Readout |
|---|---|
| ProteinGym single substitutions | Within-assay Spearman correlation with experimental measurements. Aggregate by protein within functional category, then average categories. Paired intervals resample proteins. Report full context, one-window and multi-window cases separately, plus full-context activity assays. |
| CLEAN New-392 enzyme function | Cosine nearest reference in frozen embedding space. Score shared exact EC and three-level EC labels and compare to the closest aligned sequence. Report by closest-reference identity and length. |
| DeepLoc 2.0 localization | Fit eight prespecified one-vs-rest logistic classifiers on the published training set and score the shared HPA compartments by macro and class-specific average precision. |
| TAPE remote homology | Rank training fold centroids by cosine similarity. Report top-1 and top-5 fold accuracy separately for the family, superfamily and fold holdouts. |

**ProteinGym coverage.** The catalog audits all 217 published substitution assays and all 696,311 measured single substitutions. Its scoring panel contains 145 human, other eukaryotic and selected microbial assays. It excludes viral, selected host-interaction and other out-of-panel assays. The full-context panel contains 113 assays and 271,730 measurements, including 23 activity assays. Another 20 assays use a single window covering all assayed sites, and 12 use multiple windows. Both arms use identical wild-type context. Each masked position is evaluated once per sequence/window within an arm and supplies all measured alternatives. The saved results are aggregate assay correlations. `assays.tsv` gives the eligibility decision and length for every assay.

**Embedding coverage.** Training and test proteins with noncanonical residues are counted separately in the catalog manifest. The canonical EC test set has 391 proteins, the HPA test set has 1,717, and TAPE has 718 fold-holdout examples. Exact copies of a task's test sequences are removed from its labelled reference set. Longer proteins are tiled with overlapping context and each residue is counted once when pooling. Full-context and windowed results are reported separately. Embeddings are cached by checkpoint and catalog. Completed blocks survive interruption. H100 inference uses bfloat16 weights, and CPU inference uses float32. These readouts measure transfer to held-out labels. A gain in experimental stability can still reflect better learned structure.

**Offline checks.** With both requirement sets, `requirements-external.txt` and MMseqs2 installed, run `python smoke.py` and `python smoke_external.py`. The latter uses a small fixture and explicitly simulated throughput to exercise holdout screening, cohort sizing and all four comparisons.

## Data attribution

Cite ProstT5, Foldseek, Foldcomp and AlphaFold DB. The paired-token data card lists MIT and the coordinate deposit lists CC BY 4.0. [Paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) · [Coordinate deposit](https://zenodo.org/records/14361626) · [Foldcomp](https://github.com/steineggerlab/foldcomp) · [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)

External evaluations use [ProteinGym v1.3](https://zenodo.org/records/15293562), [CLEAN](https://github.com/tttianhao/CLEAN), [DeepLoc 2.0](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) and [TAPE](https://github.com/songlab-cal/tape). The pipeline downloads data from their publishers and records digests. Cite the corresponding datasets when reporting results.
