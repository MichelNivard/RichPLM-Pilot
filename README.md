# RichPLM Pilot

Train two single-sequence protein encoders from random initialization on the same proteins. Both predict masked amino acids. From its first update the joint model also predicts the corresponding withheld Foldseek 3Di tokens and distances between sampled residue pairs. At inference both take an amino-acid sequence alone.

The default experiment uses a 114M-parameter encoder, a 5M-protein cohort and a working budget of 1,000 H100-hours. The packer accepts a ceiling of 15M proteins. Calibration sets the number of residues that both arms can actually see. The code is standalone. The original RichPLM repository, an MSA search database, a teacher checkpoint and an AlphaFold installation are unnecessary.

[Experiment, data alternatives, budget and repository review](EXPERIMENT.md)

## 1. Prepare on a CPU workstation

Use Python 3.12, curl and a local SSD. Allow about 170–200 GB free for the default build. This includes the published 63.8 GB coordinate archive and a second copy while extracting it. Fetch the archive once. The structured training inputs are much smaller.

```bash
python3.12 -m venv .venv-prep
source .venv-prep/bin/activate
python -m pip install -r requirements-prep.txt
python prepare.py work --cap 5000000
```

This downloads the pinned paired-token release, selects across all training shards, preserves the published validation and test splits, and joins the companion Foldcomp coordinate records. The default prepares geometry for a deterministic 20% draw of the training coordinate database and all available held-out structures. Set `--keep-train 1` for full coverage. The observed count for each split is in the geometry manifest. Use `--tokens-only` for a cheaper first pass. Rerunning the same full command reuses completed stages. The coordinate scan resumes from committed offsets. An interrupted token-pack build restarts that stage.

Copy only `work/pack-5000000/`, `work/geometry-5000000-0.2/` and this repository to the server. Training only reads the split directories and manifests. You can omit `identity.sqlite` on the training server. Keep it with the local pack for future coordinate joins.

## 2. Install on the GPU server

Use a site-supported CUDA-enabled PyTorch 2.5+ environment. Inside that environment, the only other training dependency is NumPy. For a CUDA module or container that already provides PyTorch, use its Python interpreter when creating the virtual environment.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
```

For a quick offline integration check on a CPU machine with both sets of requirements installed, run `python smoke.py`. It creates temporary data, runs both arms, reloads their checkpoints, fits the probes and checks that a resumed CPU run matches uninterrupted training. For GPU setup, check `python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'` inside a GPU allocation.

## 3. Calibrate, train and evaluate with Slurm

Run these commands from the repository root with the training environment active. Set the account to your Anvil AI allocation. Use persistent project or scratch paths visible from the compute nodes. The example uses paths relative to your current directory.

```bash
account=YOUR_ANVIL_AI_ACCOUNT
pack=work/pack-5000000
geo=work/geometry-5000000-0.2
runs=runs/pilot

bash submit.sh calibrate "$account" "$pack" "$geo" "$runs"
```

After both calibration jobs finish, run the budget calculation. It uses sustained non-padding residues per second for each arm, leaves a 10% time margin, and caps training at three passes through the cohort.

```bash
python budget.py "$pack" --calibration "$runs/calibrate"
bash submit.sh train "$account" "$pack" "$geo" "$runs"
```

The two Slurm arrays may run concurrently, each using one H100 at a time. Within each arm the 12-hour jobs run serially and resume from `latest.pt`. Each arm requests at most 33 × 12 = 396 hours in one submission. Completed checkpoints make later array tasks exit immediately. Submit the production arrays once. Check elapsed usage with `sacct` and your allocation balance before any additional submission. If a hardware or queue issue interrupts a job, the next task resumes from its last atomic checkpoint. Logs are written to the run directory.

Once both `train/*/final.pt` files exist, evaluate validation first. Use the test split after fixing the analysis.

```bash
bash submit.sh valid "$account" "$pack" "$geo" "$runs"
# After both validation jobs have completed
python compare.py "$runs/valid/mlm" "$runs/valid/joint"

bash submit.sh test "$account" "$pack" "$geo" "$runs"
# After both test jobs have completed
python compare.py "$runs/test/mlm" "$runs/test/joint"
```

The comparison reports joint-minus-MLM differences and paired 95% bootstrap intervals. Higher long-range contact precision and 3Di accuracy are better. Lower masked-AA negative log likelihood is better. The structural readouts are fresh probes fitted to each frozen encoder with identical training data, masks where applicable, initialization and optimizer budget.

## Running elsewhere

For another Slurm cluster, change the partition and GPU resource directive in `anvil.sbatch` to match the site. Adjust the wall times and chunk lengths together if needed. The Python entry points also run directly. Provide both arms with the same pack, geometry index, common token target, padded batch budget and seed. The MLM arm uses the geometry index only to match ordering; the encoder sees only AA IDs in every arm.

```bash
python train.py "$pack" "$runs/train/mlm" --arm mlm --geometry "$geo" --tokens 100000000
python train.py "$pack" "$runs/train/joint" --arm joint --geometry "$geo" --tokens 100000000
```

The example token target is for a short run. Each trainer finishes the last minibatch, so the two jobs overshoot by the same small number of residues. Set `PADDED_TOKENS` before calibration and leave it fixed for both production arms. The default is 8,192 padded tokens per step. Aim for sustained throughput on representative input. A short sequence-only benchmark on a single length bucket gives an optimistic budget.

## Data attribution

The AA and 3Di pairs are from Heinzinger and colleagues’ ProstT5 dataset. The coordinates come from the authors’ companion Foldcomp release of AlphaFold DB predictions. Cite ProstT5, Foldseek, Foldcomp and AlphaFold DB when reporting this experiment. The token card lists MIT and the coordinate deposit lists CC BY 4.0. The downloads retain their source terms. [Paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) · [Coordinate deposit](https://zenodo.org/records/14361626) · [Foldcomp](https://github.com/steineggerlab/foldcomp) · [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)
