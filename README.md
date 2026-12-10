# RichPLM Pilot

Does a protein language model learn more about structure when it has to predict structure from its very first update? Train two 114M-parameter encoders from the same random initialization. Both see the same amino-acid sequences and predict the same masked residues. The joint model also predicts the withheld Foldseek 3Di state at those positions and a Cα distance for every confident residue pair in each available structure. At inference, both models take an amino-acid sequence alone.

**What is the joint model optimizing?** Each update takes the arithmetic mean of four losses. Masked amino-acid prediction, masked 3Di prediction, distance error over all confident residue pairs, and distance error over confident pairs at sequence separation ≥24 each receive a coefficient of ¼. The two distance terms use the same predicted map. Sequence neighbours contribute to the global term and long-range pairs contribute to both. The sequence-only control uses masked-AA loss alone.

**Why defer multiple sequence alignments (MSAs)?** The original proposal also trains on evolutionary profiles. Computing a position-specific scoring matrix (PSSM) from a finished alignment is relatively cheap. Searching for homologues and building alignments for millions of proteins is the expensive preparation step. This pilot uses published 3Di tokens and AlphaFold coordinates, so a CPU workstation can prepare the supervision without running a structure predictor or an MSA search. With the full allocation, we can add MSA-derived profiles and coevolution targets and measure what they contribute beyond structure. [Original scaling measurements](https://github.com/MichelNivard/RichPLMpipeline/blob/be678fea486fa28c26cde72cd852457c2c1bb6fb/docs/SCALING.md)

**What counts as equal training?** The recipe below gives each arm one complete pass over the same training split. Every retained protein appears exactly once per arm, with the same crop, batch order and amino-acid mask. Slurm time limits govern checkpointing. The two jobs may use different GPU-hours. The allocation is 1,000 H100-hours, with ceilings of 400 per training arm and 200 shared across calibration, evaluation and recovery. [Experiment design, alternative datasets and original repo review](EXPERIMENT.md)

## 1. Get the code and prepare the cohort on CPU

On a workstation or cluster CPU node, use Python 3.12, curl and local SSD space. For 5M proteins, allow roughly 200 GB or more while the 63.8 GB archive, extracted database, join scratch and final tracks coexist. At a mean retained length of 220 and complete matching, the final AA/3Di and Cα tracks together use about 8.8 GB before indexes. Allow extra space if you increase the cohort.

```bash
git clone https://github.com/MichelNivard/RichPLM-Pilot.git
cd RichPLM-Pilot
python3.12 -m venv .venv-prep
source .venv-prep/bin/activate
python -m pip install -r requirements-prep.txt
python prepare.py work --cap 5000000
```

The cap includes the published validation and test splits. Filtering and deduplication determine the final training count. At most one contiguous crop of up to 512 residues is kept per protein. The maximum supported cap is 15,000,000.

## 2. Check how many proteins have usable coordinates

The default tries **every source structure in every split**. It matches by full amino-acid sequence, applies the same crop to all tracks, and keeps coordinates when at least two residues have finite Cα positions and pLDDT ≥70. A protein without usable coordinates still contributes to masked-AA and 3Di training. Read the actual counts before booking GPUs.

```bash
pack=work/pack-5000000
geo=work/geometry-5000000-1-v2
python - "$pack" "$geo" <<'PY'
import json, sys
from pathlib import Path
pack, geo = [json.loads((Path(p) / "manifest.json").read_text()) for p in sys.argv[1:]]
for split, counts in pack["splits"].items():
    c = geo["coverage"][split]
    print(f"{split}: {counts['rows']:,} proteins, {counts['tokens']:,} residues, "
          f"{c['with_coordinates']:,} proteins with coordinates ({c['fraction']:.1%})")
PY
```

**Proteins and pairs are separate choices.** The default global loss uses every distinct pair of confident residues within each retained crop. A fully confident 220-residue crop contributes 24,090 pairs to the global term and 19,306 of those pairs to the long-range term. Each distance term averages within each eligible protein, then across eligible proteins. A term with no eligible pairs in a batch contributes zero. We store three coordinates per residue and compute the distances when a batch is used. The optional `--keep-train 0.2` samples 20% of source training **structures** during preparation. The optional `--distance-mode sampled` in the trainer samples **pairs** within crops. Both defaults use all eligible data.

Rerun the same preparation command after an interruption. It reuses the downloaded archive and finished token pack, and resumes the coordinate scan at its last saved offset. If you already built the older 20% dataset, use the same `work` directory. The new full-coverage geometry gets its own directory. Keep the local `identity.sqlite` for coordinate joins.

## 3. Move the finished data and install the training environment

If preparation and training share a filesystem, continue in the same checkout and skip the transfer. Otherwise, run the following from the workstation checkout. Replace the server and project path with your account and a directory visible from the compute nodes. Use a fresh project directory for this deployment.

```bash
server=YOUR_USER@YOUR_CLUSTER
project=/path/to/shared/RichPLM-Pilot
ssh "$server" "mkdir -p '$project/work'"
git archive HEAD | ssh "$server" "tar -x -C '$project'"
rsync -a --partial --exclude=identity.sqlite "$pack" "$geo" "$server:$project/work/"
```

On the server, change into the project directory and activate the site's CUDA-enabled PyTorch environment. Create the venv with its Python. The trainer needs PyTorch 2.5–2.x and NumPy. Keep the same environment active for all submissions.

```bash
cd /path/to/shared/RichPLM-Pilot
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
```

For an optional offline CPU check, install both requirements files into one environment and run `python smoke.py`. It tests two complete passes, both distance losses and their gradients, equal component weights, checkpoint/resume and evaluation.

## 4. Calibrate on the actual H100s

Run from the server project directory. Set the account to your allocation and choose a fresh run directory. The supplied Slurm script requests one GPU on Anvil's AI partition. At another site, edit the partition and GPU resource lines in `anvil.sbatch` first.

```bash
account=YOUR_SLURM_ACCOUNT
pack=work/pack-5000000
geo=work/geometry-5000000-1-v2
runs=runs/5m-four-losses-one-pass
export PADDED_TOKENS=8192 DISTANCE_MODE=full TRAIN_PASSES=1
bash submit.sh calibrate "$account" "$pack" "$geo" "$runs"
squeue -u "$USER"
```

After **both** calibration jobs finish, run the planner. Calibration uses separate checkpoints. Production starts both models from scratch.

```bash
python budget.py "$pack" --passes "$TRAIN_PASSES" --calibration "$runs/calibrate"
```

Read `common_tokens`, `protein_presentations_per_arm` and `hours_by_arm`. The time estimates include 10% headroom. The fixed-pass target comes directly from the training manifest. If either estimate exceeds 400 hours, choose a smaller common cohort and recalibrate both arms in a fresh run directory before production. If trying 15M, prepare and measure that pack first.

## 5. Train both arms to completion

In the same shell, with the settings from step 4, submit the pair once.

```bash
TRAIN_PASSES=1 bash submit.sh train "$account" "$pack" "$geo" "$runs"
```

Each arm runs a serial Slurm array of up to 33 × 12 hours on one H100. An array task saves `latest.pt` before its wall limit and the next task resumes. The trainer writes `final.pt` only after reaching the target. Subsequent tasks exit immediately. Check job logs under `$runs` and actual billed time with `sacct`. If an array exhausts its time before completing, its checkpoint represents an unfinished arm. Both final checkpoints are required for comparison.

For a direct launch without Slurm, compute the target once and pass it to both trainers.

```bash
tokens=$(python budget.py "$pack" --passes 1 --token-value)
python train.py "$pack" "$runs/train/mlm" --arm mlm --geometry "$geo" --tokens "$tokens"
python train.py "$pack" "$runs/train/joint" --arm joint --geometry "$geo" --tokens "$tokens" --distance-mode full
```

Use a fresh run directory for this four-loss experiment. An older checkpoint resumes with its original objective. The joint training log records all four losses, their mean and eligible pair counts. The launcher defaults to one whole pass. For earlier budget-sized experiments, set `TRAIN_PASSES=auto` to select the original planner, which uses the slower measured rate to choose a common residue target and can end partway through a pass.

## 6. Compare validation, then test

```bash
bash submit.sh valid "$account" "$pack" "$geo" "$runs"
# Once both validation jobs finish:
python compare.py "$runs/valid/mlm" "$runs/valid/joint"

# After fixing the analysis, submit test and wait for both jobs:
bash submit.sh test "$account" "$pack" "$geo" "$runs"
# Once both test jobs finish:
python compare.py "$runs/test/mlm" "$runs/test/joint"
```

The comparison checks the training stream and final position, and prints the matched protein and residue counts. For one pass these should equal the training counts in step 2. The primary outcome is the paired difference in long-range contact precision at L/5. Both frozen encoders receive identically trained structural probes. The report also gives 3Di accuracy, masked-AA negative log likelihood and paired 95% bootstrap intervals.

## Data attribution

Cite ProstT5, Foldseek, Foldcomp and AlphaFold DB. The paired-token data card lists MIT and the coordinate deposit lists CC BY 4.0. [Paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) · [Coordinate deposit](https://zenodo.org/records/14361626) · [Foldcomp](https://github.com/steineggerlab/foldcomp) · [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)
