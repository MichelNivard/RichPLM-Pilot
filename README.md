# RichPLM Pilot on Anvil

**Start with `100m` at 512 residues.** Train three models from scratch, evaluate them together, then decide whether to start `400m` at 768. Use 1,024 for `600m` and `1b`. Each size is a separate decision. The launcher submits one phase for one size at a time.

The Anvil jobs use the Speedrun engram, Muon for encoder matrices and grouped AdamW for the other parameters. At the [projected H200 rates](#time-and-allocation), the default packed BF16 runs take about **384 GPU-hours through 400M** and **844 through 600M**. With selective FP8, those estimates fall to **345** and **739 GPU-hours**. **Calibrate on the target H100 before training each size.** The previews below submit no jobs.

```bash
bash submit.sh plan
bash submit.sh plan --speed-factor 0.8
bash submit.sh plan --backend mixed
bash submit.sh plan --backend mixed --speed-factor 0.8
```

[Run the experiment](#run-the-experiment) · [Hugging Face setup](#set-up-hugging-face-uploads) · [Retry an upload](#verify-or-retry-an-upload) · [Restart a job](#restart-a-job) · [Evaluate and pause](#evaluate-and-pause) · [Measurement details](#where-the-numbers-come-from)

## Learning more from each protein

The eight-loss Speedrun model needed only **5 million proteins** to reach a lower validation loss than the original eight-loss model reached after **15 million** (2.37409 versus 2.38923 nats per masked amino acid). Speedrun finished at **2.20338** after 15 million. All four runs used the same 214,270 masked positions across 5,000 held-out proteins. Lower is better.

![Held-out masked amino-acid loss through 15M proteins. Final losses were 2.45587 for MLM alone, 2.41698 for five losses, 2.38923 for eight losses and 2.20338 for Speedrun with eight losses.](RichPLM-15M-MLM.png)

### How structure and evolution help predict amino acids

Consider two residues far apart in the sequence that sit next to each other in the folded protein. A distance loss teaches the shared encoder about that contact even when neither residue is masked. The [five-loss model](#what-the-three-models-learn) combines masked language modeling (MLM) with two distance losses, local structural environments (3Di) and evolutionary information (CS219). The eight-loss model also predicts backbone torsions, bond angles and side-chain torsions. All these targets train the same encoder. At inference it needs only the amino-acid sequence.

In the three original runs at 15M proteins, adding the first four auxiliary losses reduced held-out MLM loss from **2.45587 to 2.41698**. Adding the three angle losses brought it to **2.38923**. That is a gain in **sample efficiency**. The extra predictions take computation during training, but each protein supplies more information about which amino acids fit its context.

### How Muon affected loss and training time

Inspired by [Keller Jordan’s modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), we tested [Muon](https://github.com/KellerJordan/Muon) in [RichPLM-Speedrun-HF](https://github.com/MichelNivard/RichPLM-Speedrun-HF). Muon approximately orthogonalizes the momentum updates for attention and feed-forward weight matrices. AdamW handles the remaining parameters, including embeddings and prediction heads.

The [1M-protein comparisons](https://github.com/MichelNivard/RichPLM-Speedrun-HF/blob/1fa435bee3e5d5d813a633953492923453c23231/results.csv) separate the optimizer change from the rest of the recipe. Each run used eight losses and 3,295 updates on one H200.

| Training recipe | Held-out MLM loss ↓ | Trainer time |
| --- | ---: | ---: |
| AdamW, packed attention, 10% dropout | 2.60956 | 747 s |
| Muon + AdamW, same packing and dropout | 2.53095 | 761 s |
| Full Speedrun recipe | **2.48426** | **627 s** |

Switching the encoder matrices to Muon improved loss at the same update count and cost 14 extra seconds. The full recipe also tuned learning rates by parameter group, added a lookup table for neighboring amino acids (the engram), disabled dropout and used selective FP8. The full recipe reached a lower loss in **16% less trainer time** than the packed AdamW run.

### How the eight objectives changed

![Original and Speedrun training curves for MLM, CS219, 3Di, three angle losses and two distance losses. All eight were lower for Speedrun over the final million proteins.](RichPLM-15M-eight-losses.png)

Each curve averages **training losses** from logged batches over the preceding million proteins. Speedrun finished lower on all eight. The largest reductions over 14–15M were in global (30.9%) and long-range (29.2%) distance loss. CS219 changed the least (1.9%). The distance percentages refer to squared errors on the log scale.

The original runs used 10% dropout and a 5M schedule followed by a 10M continuation. Speedrun used one 15M schedule and added about 15M engram parameters to the same 16-layer backbone. The runs logged different batches after 5M. Only MLM was measured on the fixed validation panel. These single runs compare complete recipes, so the 15M gap cannot be attributed to Muon alone.

## One pass of UniRef90

The [release totals](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03/blob/a33918e2c5dee56f0197655cd7b7d732b14fff78/build/complete.json) cover 138,315,685 verified representatives and 43,599,741,422 residues. Use 5,000 proteins for validation and **138,310,685 training examples per model**. Every training protein appears once. A chain longer than the context contributes one deterministic contiguous crop, selected by its sequence hash. This leaves some residues in long proteins unseen. Each size has its own token budget. Compare the three loss settings **within a size** because context and model capacity both change between stages.

### Time and allocation

**With 1,000 GPU-hours, the decision point is 600M.** If the H100s sustain 80% of the projected H200 rates, all three sizes through 600M would take about **1,049 GPU-hours with packed BF16** or **918 with selective FP8**. Check the measured plan and the remaining balance after 400M.

The table covers a full pass for each of the 1-, 5- and 8-loss models. Mixed uses BF16 with selective FP8 in the middle layers. Only the eight-loss model has Muon timings, so the preview budgets the same training time for each model. The [rate estimates](#where-the-numbers-come-from) assume the larger batches improve BF16 throughput as much as they improved mixed precision. Without that gain, packed BF16 would take about **919 GPU-hours through 600M** at the original batch rates. Once all three H100 calibrations for a size are available, the planner uses each model’s measured rate.

| Backend | Size | Context | Real residues | Hours per model | Jobs per model | Stage GPU-h | Cumulative GPU-h | Cumulative at 80% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed BF16 | `100m` | 512 | 39.56B | 26.7 | 1 | 95.6 | 95.6 | 117.6 |
| Packed BF16 | `400m` | 768 | 42.52B | 85.0 | 3 | 288.0 | 383.5 | 475.7 |
| Packed BF16 | `600m` | 1,024 | 43.42B | 137.2 | 4 | 460.3 | 843.8 | 1,049.1 |
| Packed BF16 | `1b` | 1,024 | 43.42B | 231.4 | 6 | 771.2 | 1,615.0 | 2,011.2 |
| Mixed | `100m` | 512 | 39.56B | 24.4 | 1 | 88.1 | 88.1 | 108.2 |
| Mixed | `400m` | 768 | 42.52B | 75.5 | 2 | 256.6 | 344.6 | 427.0 |
| Mixed | `600m` | 1,024 | 43.42B | 117.1 | 3 | 394.0 | 738.6 | 917.6 |
| Mixed | `1b` | 1,024 | 43.42B | 196.5 | 5 | 656.0 | 1,394.6 | 1,735.8 |

Each model runs on one GPU. Hours per model exclude overhead. The stage budget sums the three runs, adds 10% for startup, checkpoints, in-loop validation and variability, then adds 1.5 GPU-hours for calibration and 6 for evaluation. Each backend starts a separate cumulative total. Only the last column applies the 0.8 speed factor. This leaves the 7.5 fixed hours per stage unchanged. The planner applies `--speed-factor` to all rates, including local measurements. Totals use unrounded values.

**Elapsed time depends on scheduling.** With three GPUs running concurrently at the projected rates, allow about 29, 93, 151 and 255 hours of training by size for packed BF16, or 27, 83, 129 and 216 for mixed precision, including the margin. Add calibration, evaluation, CPU preparation, transfers, queue waits and review. For a direct jump from 100M to 1B, budget about 867 GPU-hours with packed BF16 or 744 with mixed precision at the projected rates.

Each training job allows 46 hours under a 48-hour Slurm limit. The job count rounds up separately for each model after the 10% margin. Jobs exit on completion. If every reservation through 600M ran the full 48 hours, training alone would use 1,152 GPU-hours for packed BF16 or 864 for mixed precision at the listed job counts. The launcher does not enforce an account-wide cap.

## Speedrun encoder

The 1-, 5- and 8-loss runs share the encoder from the [15M-protein Speedrun recipe](https://github.com/MichelNivard/RichPLM-Speedrun-HF/tree/1fa435bee3e5d5d813a633953492923453c23231). The engram reads **only the corrupted amino-acid sequence**. One table uses neighbours at −1 and +1. The other uses −2, −1, +1 and +2. Both exclude the centre. The alphabet contains 20 residues, a boundary and a mask. Keys are formed separately for each chain before packing.

Each lookup returns a vector of the width below. A bias-free projection combines the two vectors, then a learned gain per channel, initialized to 0.25, scales the addition to the token and position embeddings. All transformer layers are retained. Dropout is zero. No structural labels, protein names or family annotations enter the network.

| Backbone preset | Layers × hidden width | Context shown | Width per lookup | Engram parameters | Total with 8 losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| `100m` | 16 × 768 | 512 | 64 | 15,122,432 | 129,361,186 |
| `200m` | 16 × 1,024 | 512 | 64 | 15,155,456 | 217,805,090 |
| `400m` | 32 × 1,024 | 768 | 64 | 15,155,456 | 419,607,074 |
| `600m` | 32 × 1,280 | 1,024 | 128 | 30,375,680 | 662,096,930 |
| `1b` | 36 × 1,536 | 1,024 | 128 | 30,441,472 | 1,052,827,682 |

The preset determines engram width independently of context. `200m` is available through `train.py --model-size 200m`. The 15M-protein experiment used the `100m` preset with eight losses. The larger presets have short eight-loss measurements below.

Muon updates the encoder attention and feed-forward matrices with five Newton–Schulz steps. AdamW uses 10× the base rate for token, position and engram tables, 3× for prediction heads and 1× for remaining parameters. The two optimizers have independent peak rates. Both use a 3% warmup and cosine decay to 10% of peak by real residue count. The global gradient norm limit is 1.0.

### UniRef90 training defaults

The 1-, 5- and 8-loss arms share these settings within each size. The batch is a ceiling on padded tokens per update. The number of real residues varies with sequence length.

| Preset | Padded tokens | AdamW base peak | Muon peak | Eight-loss H200 peak |
| --- | ---: | ---: | ---: | ---: |
| `100m` | 98,304 | 0.00030 | 0.012 | — |
| `200m` | 49,152 | 0.00030 | 0.012 | — |
| `400m` | 46,080 | 0.00030 | 0.012 | 56.77 GB |
| `600m` | 36,864 | 0.00024 | 0.012 | 58.81 GB |
| `1b` | 23,040 | 0.00008 | 0.004 | 52.35 GB |

Short eight-loss H200 tests with selective FP8 used identical examples and masks within each size. Increasing the three largest batches by 50% raised throughput by 9.6%, 10.7% and 16.9%, respectively. The peaks above are sampled whole-device usage in decimal GB. They cover the tested mixed-precision path only. Verify memory on the target GPU and backend.

At 1B, reducing only the AdamW base peak by 20% lowered clipping from 10 to 6 of the last 80 updates. Mean held-out MLM loss across steps 160, 200 and 240 went from 2.67635 to 2.67395 nats. The 600M preset applies the same 20% reduction by extrapolation. Its batch test used 0.00030. Only 1B received a learning-rate comparison. These single-seed checks cover early training.

Use `model.load_checkpoint_model(path, device)` for inference. It reads the saved engram dimensions and supports the original Speedrun model and older checkpoints without an engram. The historical `--arm` interface retains the original encoder and AdamW. Use a fresh run directory for a new recipe. Resume an older run with its original code.

## What the three models learn

Each model starts from the same encoder initialization and sees the same crops, minibatch order and masked positions within a size. Inputs are amino acids only. The number in each run directory identifies the loss recipe.

| Run | Training targets | Coefficients |
| --- | --- | --- |
| `1` | Masked amino acids (MLM) | 100% MLM |
| `5` | MLM, 3Di, CS219, global and long-range Cα log distance | 20% each |
| `8` | All five plus backbone torsions, bond angles and side-chain reconstruction angles | 20% MLM and 80% divided equally among seven auxiliaries |

These are fixed loss coefficients. Gradient magnitudes can differ. The two distance terms use all eligible pairs with pLDDT ≥70 at both ends. The global target is capped at 64 Å. The long-range term uses sequence separation ≥24 with an uncapped target. Only 22,406,440 of 138,315,685 proteins have CS219. Its cross-entropy averages over labeled positions, including unmasked ones. State 219 is ignored. A batch with no labels contributes zero to that term. Missing CS219 never removes a protein.

The three Foldcomp fields stay separate. The loader decodes `minimum + code × step` for the selected targets in each batch. Torsions use sine and cosine, bonds use training-only means and standard deviations, and undefined slots are masked. To run a custom subset, use the [separate head instructions](LEGACY.md#optional-foldcomp-prediction-heads) with `--arm` and an explicit token budget. That historical interface gives each enabled term equal weight.

The source is [RichPLM UniRef90 2025_03](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03/tree/a33918e2c5dee56f0197655cd7b7d732b14fff78). `uniref90.py` verifies the pinned shard receipts, sequence hashes and track alignment. It reserves the first 5,000 rows as a fixed internal panel and checks for exact sequence overlap with training. The panel comes from the start of the release and may have different coverage from later shards. This check allows related sequences. External benchmark exclusion and homology screening would require a separately defined split.

## Run the experiment

### 1. Set up on Anvil

The default `--backend packed` compiles the BF16 blocks and uses PyTorch’s variable-length CUDA FlashAttention kernels. It requires no Transformer Engine installation. If those kernels are unavailable, choose `--backend native` for ordinary compiled BF16 attention.

For the H200 Speedrun precision schedule, choose `--backend mixed` with a compatible NVIDIA Transformer Engine installation. The tested H200 image was `nvcr.io/nvidia/pytorch:25.06-py3`. Its PyTorch build requires NumPy 1.x. Inside that image, install `numpy==1.26.4` and `pyarrow==19.0.1` in place of the packages in the site setup below. Only inner-layer linear projections use FP8, from 3% to 80% of real residues. The first and last two layers, embeddings, attention and heads stay out of FP8. A short full-corpus calibration may measure only the BF16 warmup.

Pass the same backend to `calibrate`, `plan` and every `train` invocation. Use a fresh root when changing backend or migrating an earlier experiment. The launcher checks the batch, engram width, backend and both optimizer peaks against the saved calibration. Recalibrate after changing the batch or either peak. Keep the original checkout for any existing run.

Use the [Anvil AI queue](https://support.access-ci.org/documentation/resources/anvil-ai) for the H100s. Each node has four 80 GB H100s. These jobs each request one GPU on `ai`. Purdue lists a [48-hour limit](https://docs.rcac.purdue.edu/userguides/anvil/jobs/) and separate CPU and AI accounts. Check your allocation and quotas first.

```bash
mybalance
myquota
showpartitions
module spider pytorch
```

Load a site environment with Python 3.11 or 3.12 and CUDA-enabled PyTorch 2.5–2.x. Use that same environment for submissions after reconnecting. The scripts need `curl`, `flock`, NumPy 2 and PyArrow 16–26. Replace the two account names below with the entries from `mybalance`.

```bash
cd "$PROJECT"
git clone https://github.com/MichelNivard/RichPLM-Pilot.git
cd RichPLM-Pilot
git rev-parse HEAD
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'numpy>=2,<3' 'pyarrow>=16,<27'
python -c 'import numpy, pyarrow, torch; torch.from_numpy(numpy.zeros(1)); print(torch.__version__, torch.version.cuda); assert torch.version.cuda'
export CPU_ACCOUNT=YOUR_CPU_ACCOUNT
export AI_ACCOUNT=YOUR_AI_ACCOUNT
export ROOT="$SCRATCH/richplm-uniref90"
export ARCHIVE="$PROJECT/richplm-uniref90-results"
export SIZE=100m
mkdir -p "$ROOT" "$ARCHIVE"
git rev-parse HEAD > "$ARCHIVE/code-commit.txt"
```

Use a fresh `ROOT` for a new experiment. For a first check without Slurm, run `OMP_NUM_THREADS=1 python -m unittest test_engram test_recipes test_uniref90 test_anvil90` on a CPU worker. Keep the checkout, Python environment, pack path and batch unchanged across restarts. Store active files on scratch and copy checkpoints to durable storage after each wave. [Purdue documents a 30-day scratch purge](https://docs.rcac.purdue.edu/userguides/anvil/using_ai_agents/). Keep a durable copy of any pack you need after a long pause, or rebuild it from the pinned input and check the manifest hash.

### Set up Hugging Face uploads

**If you run the jobs, publish the models under your own Hugging Face account.** Use one public model repository for all sizes and loss settings in this experiment. You can use the public training dataset without access to the owner's account. Once you finish setup, each `train` and `evaluate` submission queues a separate CPU job to upload completed models or results.

**On your laptop**

1. [Sign up for Hugging Face](https://huggingface.co/join) and confirm your email, or sign in to your own account.
2. Open [New Model](https://huggingface.co/new). Select **your personal username** as the owner, enter `RichPLM-Anvil-UniRef90`, choose **Public** and create the model. Anyone can download the files you publish. Reuse this repository when resuming the same experiment.
3. Create a [fine-grained token](https://huggingface.co/settings/tokens) on your account named `richplm-anvil`. Give it read and content write permissions only for the repository you just created. Keep the token private.

**On Anvil or another SSH server**

Connect by SSH and activate the environment used for jobs. At the login prompt, choose **Paste an access token** and paste your token into the hidden prompt. Alternatively, choose browser login and approve the displayed code on your laptop using your own account. The commands below use the signed-in Hugging Face username to set the upload destination.

```bash
cd "$PROJECT/RichPLM-Pilot"
source .venv/bin/activate
python -m pip install -r requirements-hub.txt
export RICHPLM_HF_VISIBILITY=public
export HF_HOME="$HOME/.cache/richplm-anvil"
unset HF_TOKEN HF_TOKEN_PATH HUGGING_FACE_HUB_TOKEN RICHPLM_HF_REPO
install -d -m 700 "$HF_HOME"
(umask 077 && hf auth login --no-add-to-git-credential)
```

After login succeeds, run this check before submitting training jobs.

```bash
HF_USER=$(python -c 'from huggingface_hub import whoami; print(whoami()["name"])')
export RICHPLM_HF_REPO="${HF_USER:?Check your Hugging Face login}/RichPLM-Anvil-UniRef90"
python hf_upload.py --check
```

Confirm the printed URL points to **your own public model repository**. The check verifies write access and visibility without uploading anything. If it fails, run `hf auth whoami` and check the account, repository name and token permissions. For a separate experiment, choose a fresh repository name and update the name in the export above.

For a first deployment, check the cached login and network access from a short CPU allocation as well. This requests CPU time and uploads nothing.

```bash
srun --account "$CPU_ACCOUNT" --partition shared --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --time=00:05:00 python hf_upload.py --check
```

**After reconnecting**, activate the same environment and restore the exports for `HF_HOME`, `RICHPLM_HF_VISIBILITY`, `CPU_ACCOUNT`, `AI_ACCOUNT`, `ROOT`, `ARCHIVE` and `SIZE`. Keep `HF_TOKEN`, `HF_TOKEN_PATH` and `HUGGING_FACE_HUB_TOKEN` unset. Rerun the three lines above starting with `HF_USER=` to set and verify the destination. The [Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login) keeps the login under [`HF_HOME`](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) in your private home directory. Anvil workers must be able to read it. Keep credentials out of Git, shared project folders, Slurm scripts, command arguments and logs. To disable publication for new submissions, run `unset RICHPLM_HF_REPO`. When all transfers finish, you can run `hf auth logout` with the same `HF_HOME` and revoke the dedicated token.

**Check the submission preview.** With `RICHPLM_HF_REPO` and `CPU_ACCOUNT` exported, the training preview shows the H100 jobs and one `r90-upload` job on `shared`. The CPU job waits for all the submitted jobs in that wave to end, including any that fail. It uploads only completed arms. A clean 46-hour pause with no finished models produces no Hub commit. Calibration and packing never upload. Each transfer requests four CPU cores for up to two hours. It adds no GPU-hours and has its own queue wait. The size-by-size review pause still applies.

The Hub uses paths such as `100m/8-loss/final.pt` and `400m/5-loss/final.pt`. Each completed arm includes its native weights, `model.json` with the configuration and SHA-256, and `validation_curve.json`. After evaluation, the uploader adds `evaluation.json`. It adds the [model card](MODEL_CARD.md) if the Hub repository has no README. Resumable `latest.pt` files, raw logs, training examples and credentials stay off the Hub. Keep archiving the training state after each window.

### 2. Prepare one context on CPU

Each context reads approximately 1.19 TB over the network, one verified shard at a time. A finished pack uses up to 1.45 TB, plus transient shard and checkpoint space. Allow at least 1.6 TB free for one active context. The three contexts together require roughly 4.2 TB for packs. The 600M and 1B runs reuse the same 1,024 pack. Choose a CPU account that can access the Hub. This preparation runs on `shared` and consumes CPU allocation.

```bash
bash submit.sh pack --root "$ROOT" --size "$SIZE" --account "$CPU_ACCOUNT"
bash submit.sh pack --root "$ROOT" --size "$SIZE" --account "$CPU_ACCOUNT" --execute
squeue -u "$USER"
ls -lt "$ROOT/logs"
```

The first command previews the request. The second submits it. Wait until it exits successfully. For an interrupted download or CPU time limit, rerun the same submission. `progress.json` records completed shards. The packer rolls back incomplete appends and checks the next shard. The final `manifest.json` and `geometry/manifest.json` must both exist. A complete pack is reused automatically.

### 3. Calibrate all three models

```bash
bash submit.sh calibrate --root "$ROOT" --size "$SIZE" --account "$AI_ACCOUNT" --execute
squeue -u "$USER"
```

Wait for the three jobs. Each requests 30 minutes and runs a disposable 20-minute trial, including two maximum-length batches with optimizer state allocated by the second step. It uses the same encoder, precision path, optimizer, batch and context as training. Check `$ROOT/$SIZE/cal-*/{1,5,8}/calibration.json` and the logs. The launcher requires matching H100 measurements for all three models, at least 200 optimizer steps and at least 10% spare VRAM by peak PyTorch reservation. It discards the first 100 steps for throughput.

```bash
bash submit.sh plan --root "$ROOT" --size "$SIZE"
bash submit.sh train --root "$ROOT" --size "$SIZE" --account "$AI_ACCOUNT"
mybalance
```

The plan now uses the pack's exact non-padding training token count and each measured H100 rate. The training preview prints the proposed windows. If a batch runs out of memory or leaves too little headroom, reduce it **before training**. For example, on `1b` add `--batch 15360` to `calibrate`, `plan` and every `train` invocation. Recalibrate all three at that batch. Save the failed logs. For an interrupted calibration at the same batch, move the failed trial directory aside before retrying. Do not mix batch sizes within a comparison.

### 4. Submit one training window

```bash
bash submit.sh train --root "$ROOT" --size "$SIZE" --account "$AI_ACCOUNT" --execute
squeue -u "$USER"
ls -lt "$ROOT/logs"
```

Record the printed job IDs. With Hub publication configured, the last ID is the CPU upload. Check its [upload receipt](#verify-or-retry-an-upload) once the transfer finishes. Use `sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode,AllocTRES` after each job. Inspect each `steps.jsonl` for finite losses and throughput, and each `validation_curve.json` for fixed-mask MLM loss. The first 3% of real residues are learning-rate warmup, followed by cosine decay to 10% of peak. The short calibration cannot establish stability through warmup. Stop and investigate non-finite gradients, repeated timeouts or unexpected exposure differences.

### Restart a job

The trainer writes `latest.pt` after 100 updates, every 4,000 updates and at the end of each window. It contains model, optimizer, random states, step, minibatch cursor and exposure counters. `final.pt` appears once a complete pass finishes. The lightweight final model is for evaluation. A successful Slurm exit can mean a clean pause.

After all jobs in the wave have stopped, archive the state and inspect the next submission.

```bash
mkdir -p "$ARCHIVE/$SIZE" "$ARCHIVE/logs"
rsync -a "$ROOT/$SIZE/" "$ARCHIVE/$SIZE/"
rsync -a "$ROOT/logs/" "$ARCHIVE/logs/"
mybalance
bash submit.sh train --root "$ROOT" --size "$SIZE" --account "$AI_ACCOUNT"
```

If the preview lists unfinished runs and there is sufficient balance, repeat the `train` command with `--execute`. The same paths resume from `latest.pt` and skip completed arms. Never submit the same wave twice while it is queued or running. If a job failed before its first checkpoint, inspect and move the incomplete run directory aside before starting that arm afresh. After scratch loss, restore the archived size directory to `$ROOT/$SIZE` and restore or rebuild its matching pack first.

### Evaluate and pause

When all three `final.pt` files exist, submit evaluation. Each job has a two-hour limit.

```bash
bash submit.sh evaluate --root "$ROOT" --size "$SIZE" --account "$AI_ACCOUNT" --execute
squeue -u "$USER"
```

Wait for all three `eval/*/summary.json` files and the separate upload job if enabled. Verify the three evaluation summaries on the Hub, then run the checks.

```bash
bash submit.sh review --root "$ROOT" --size "$SIZE"
rsync -a "$ROOT/$SIZE/" "$ARCHIVE/$SIZE/"
mybalance
```

Review checks exposure, masks, training settings and probe steps. Compare the final fixed-mask MLM negative log likelihood on all 5,000 held-out proteins (lower is better). For a separate structural check, the evaluator splits those same 5,000 proteins deterministically into 2,500 to fit fresh probes for 2,000 updates on frozen encoders and 2,500 to score them. It reports 3Di and CS219 accuracy and long-range top-L/5 contact precision (higher is better, separation ≥24 and Cα distance <8 Å). The eight-loss summary also reports angle errors in degrees. The evaluation is internal. It does not establish mutation-effect accuracy or performance on remote homologs.

**Stop after each size.** Inspect the curves and matched probe results, record which setting improved and the actual GPU-hours, then decide whether the evidence and remaining balance justify the next three runs. No command schedules a larger size. To proceed, set `export SIZE=400m` and repeat steps 2–4 and evaluation. Use `600m` or `1b` only after a new review. Step 2 reuses an existing 1,024 pack.

## Verify or retry an upload

After a wave, inspect `$ROOT/logs/r90-upload-*.log` and `$ROOT/$SIZE/hub/receipt.json`. A successful transfer records the Hub revision and file hashes after comparing the remote files to the local copies. Check for the expected size and loss folders on the Hub. A prior receipt can cover only a subset of the models. Check all three folders again after evaluation.

**Share the verified public link with Michel** after each size. Copy the final URL containing `/tree/` from the evaluation upload log. It identifies the exact revision and model size. Keep your token and login details private.

If a transfer failed or you enabled uploads after training, submit just the CPU job. Use `--root "$ARCHIVE"` in place of `--root "$ROOT"` when the archived copy contains all the files.

```bash
bash submit.sh upload --root "$ROOT" --size "$SIZE" --account "$CPU_ACCOUNT"
bash submit.sh upload --root "$ROOT" --size "$SIZE" --account "$CPU_ACCOUNT" --execute
```

On a different server with internet access, install `requirements-train.txt` and `requirements-hub.txt` in the checkout, follow the same login steps and point `ROOT` at the copied results directory containing `100m/`, `400m/` or another size folder. No Slurm account, GPU or dataset pack is needed for this retry. Run the first command to preview the files and the second to transfer them.

```bash
python hf_upload.py --root "$ROOT" --size "$SIZE"
python hf_upload.py --root "$ROOT" --size "$SIZE" --execute
```

An identical retry leaves existing files unchanged. A different file at the same path stops the upload. Check the experiment and select a fresh destination before publishing a different run. If a simultaneous commit changed the remote revision, inspect it and retry. A transfer failure leaves the local models intact.

## Download a model

Anyone with the public link can download the models without signing in. From the RichPLM-Pilot checkout, replace `OWNER/MODEL` and `REVISION` with the corresponding parts of the shared link `https://huggingface.co/OWNER/MODEL/tree/REVISION/SIZE`. Choose a model folder available at that revision. The example loads the 100M model with eight losses.

```bash
export RICHPLM_HF_REPO="OWNER/MODEL"
export HF_REVISION="REVISION"
python - <<'PY'
import hashlib, json, os
from pathlib import Path
from huggingface_hub import hf_hub_download
from model import load_checkpoint_model

def get(filename):
    return Path(hf_hub_download(
        repo_id=os.environ["RICHPLM_HF_REPO"], revision=os.environ["HF_REVISION"],
        filename="100m/8-loss/" + filename,
    ))

meta = json.loads(get("model.json").read_text())
weights = get("final.pt")
with weights.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
model, checkpoint = load_checkpoint_model(weights, "cpu")
print(model.preset, checkpoint["signature"]["losses"], "losses")
PY
```

These are native RichPLM PyTorch checkpoints. Only load a release you trust. Use Anvil's archived `latest.pt` if you need to resume training.

## Where the numbers come from

[The planner](anvil90.py) uses eight-loss Muon runs on one H200. Rates count real residues per second, excluding padding. The first pair of rates below describes the reference batches. The last pair gives the approximate rates used for the [current batch sizes](#uniref90-training-defaults).

| Size | Reference batch | Packed BF16 | Mixed | Current batch | Packed estimate | Mixed estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `100m` | 98,304 | 411,640 | 450,155 | 98,304 | 411,640 | 450,155 |
| `400m` | 30,720 | 126,805 | 142,782 | 46,080 | 138,978 | 156,489 |
| `600m` | 24,576 | 79,413 | 93,028 | 36,864 | 87,910 | 102,982 |
| `1b` | 15,360 | 44,583 | 51,984 | 23,040 | 52,118 | 61,373 |

- **100M.** The [1M Speedrun results](https://github.com/MichelNivard/RichPLM-Speedrun-HF/blob/1fa435bee3e5d5d813a633953492923453c23231/results.csv) cover 282,385,238 residues in 686.001 trainer seconds for `muon-nodrop` and 627.306 for `engram-groups-mixed`. The packed run is a proxy. It used Muon at 0.006 and lacked the engram and grouped AdamW rates.
- **400M to 1B.** The [December 24 H200 trials](https://huggingface.co/MichelNivard/RichPLM-Speedrun-8-H200-calibration-dec24) used the engram and Muon. The archive and job logs may require owner access. The reference packed rates for 400M and 1B come from dividing the mixed rates by the reported speed ratios of 1.126 and 1.166. The 600M packed rate was measured directly. See the [400M](https://huggingface.co/jobs/MichelNivard/6b2d5c401ba84414f28f85ee) and [600M](https://huggingface.co/jobs/MichelNivard/6b2d5dcfb24e6835cb64e75c) reference runs.
- **Larger batches.** Selective FP8 throughput increased by 9.6%, 10.7% and 16.9% at 400M, 600M and 1B. We apply those rounded ratios to the reference rates, except for mixed 1B where the tuned AdamW retest measured 61,373 residues/s directly. The 600M trial preceded its AdamW reduction. The larger-batch BF16 column is an extrapolation. The `native` preview uses packed BF16 as a proxy until calibrated.

For each model, training hours equal real residues divided by throughput and by 3,600. Training jobs equal `ceil(1.10 × training hours / 46)`. Before calibration, a smaller custom batch uses the reference rate, and a larger one uses the current estimate. The full pack supplies the exact residue count. [Calibrate each model](#3-calibrate-all-three-models) with the intended batch and backend to replace the estimates.

For the crop estimate, we sampled 62,670 lengths across 63 of 1,262 shards. Reproduce the selection with Python `random.Random(202603).sample(range(1262), 63)` and row group `random.Random(56987 + shard_id).randrange(n_groups)`. Weight each group's raw and cropped residue sums by its shard's number of row groups. Multiply the ratio of those weighted sums by the release residue total. Estimated retention is 90.74%, 97.53% and 99.59% at 512, 768 and 1,024. The initial rounded estimate includes the small holdout. The completed pack supplies the exact count excluding validation.

See [legacy experiments](LEGACY.md) for the earlier screened UniRef30, PSSM and multi-GPU workflows. Those use `bash submit.sh legacy ...` and separate run directories.
