> **Historical workflow.** For the current UniRef90 1/5/8 experiment, use the [main README](README.md). Defaults mentioned below apply only to this older workflow.

# RichPLM Pilot

Does predicting structure and evolutionary context improve a protein language model at the same sequence exposure? Two identical encoders start with the same weights and see the same corrupted amino-acid sequences. The baseline predicts masked amino acids. **The default joint model (v9) averages five losses** for masked amino acids, observed 3Di, CS219, global log distance and long-range log distance. Both models need only amino acids at inference.

The [base dataset](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) supplies every default target. CS219 already encodes evolutionary context as discrete states. The default workflow skips the companion PSSM download and join. [Optional v10 preparation](#optional-v10-profile-supervision) adds two distributional targets.

## Optional Foldcomp prediction heads

`train.py --foldcomp-heads` adds any subset of the following losses. Omit the option for the original model and checkpoint format. The names match the three nested columns of the [335-protein pilot](https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/viewer/default/data). Each selected head is a separate linear projection from the final encoder state. Only the selected heads are allocated and their labels read.

| Name | Output per residue | Loss |
|---|---|---|
| `backbone_torsion` | Three sine/cosine pairs for φ, ψ and outgoing ω | Mean squared error on both components |
| `bond_angle` | Three standardized values for N–Cα–C, Cα–C–N and C–N–Cα | Mean squared error using training-only means and standard deviations |
| `sidechain_torsion` | Up to 11 sine/cosine pairs in [native slot order](https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/blob/main/slots.json) | Mean squared error on defined slots |

The side-chain stream includes O and Cβ placement angles as well as more distant atoms. It is broader than canonical χ angles. Each group contributes one term averaged over its observed angles, including at visible amino acids. All three together turn the default five-term joint objective into an equal-weight mean of eight terms. Termini with missing angles, absent slots and padding have zero weight. The pLDDT filter for Cα distances stays separate. The encoder never receives angle labels, slot masks or compression parameters.

### Reproduce the pilot on CPU

From this checkout, use Python 3.11 or later with NumPy 2, PyArrow 16 or later and PyTorch 2.5 or later. These commands use the single public Parquet file and run locally.

```bash
mkdir -p work
rev=3735eeeee180a904fd19da6757747ccd31c9d0b8
curl -fLsS "https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/resolve/$rev/data/data-00000-of-00001.parquet" -o work/pilot.parquet
echo '5964e5e07eed88d0f52d3cdd9c81241c22bf025c3afb3757ea527620afc03fbf  work/pilot.parquet' | sha256sum -c -
python smoke_foldcomp.py work/pilot.parquet
```

The check runs all eight combinations using a small two-layer encoder. Each run updates on 299 proteins and scores 22 validation and 14 test proteins without gradients. The split uses a hash of the UniRef30 cluster ID, with each unique sequence retained once. The default 512-residue context crops 12 chains, leaving 59,114 residues and 641,019 observed angles. A separate fixed-batch check fits eight training proteins to confirm all three losses can decrease.

### Train and evaluate an ablation

Prepare once, then use a fresh run directory for each selection. Pass just `--foldcomp-heads bond_angle` for one head, or list two or three names in any order. Keep the same seed and pack across runs. To train with the regular model, remove `--tiny` and choose a suitable device and batch budget.

```bash
export OMP_NUM_THREADS=2
pack=work/foldcomp
run=work/all-angles
python foldcomp_pack.py work/pilot.parquet "$pack"
tokens=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["splits"]["train"]["tokens"])' "$pack/manifest.json")
python train.py "$pack" "$run" --arm joint --tiny --device cpu \
  --tokens "$tokens" --padded-tokens 2048 --log-every 1 \
  --foldcomp-heads backbone_torsion bond_angle sidechain_torsion
python evaluate.py "$pack" "$pack/geometry" "$run/final.pt" "$run/valid" \
  --device cpu --split valid --probe-steps 2
```

`foldcomp_pack.py` accepts a Parquet file or a directory of shards. It decodes `minimum + code * step` to degrees once, before applying the amino-acid crop. The local memory-mapped tracks cost 68 bytes per residue for all three groups. To pack fewer columns, give the packer the same `--foldcomp-heads` option. Training can then select any subset of the prepared groups. For a longer context, supply `--context 768` or `--context 1024` at pack time. The trainer also accepts the existing `--model-size` presets. The original UniRef30 snapshot lacks these columns, so its established production workflow keeps the original objectives.

`steps.jsonl` reports losses and label counts. The checkpoint stores the enabled heads and bond statistics. Resuming with a different set of heads fails. In `summary.json`, `native_foldcomp` reports mean absolute error in degrees across valid angles and separately at positions selected for MLM, with circular differences for torsions. For sequence-only prediction, call `model(ids, valid, objectives=tuple(model.foldcomp_heads))` on a loaded model and convert each prediction with `model.angle_degrees(name, output[name])`.

## Choose model size and context

Set these two variables before step 1. Omitting both keeps the original **100M preset and 512 residues**. For the largest option, use `size=1b` and `context=1024`.

```bash
size=100m      # 100m, 200m, 400m, 600m or 1b
context=512    # 512, 768 or 1024 residues
```

All 15 combinations use the same [UniRef30–AFDB dataset](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) and five-loss default. Size labels are rounded. Parameter counts below include all five-loss heads at the 512-residue setting. Longer contexts add one learned vector and one distance bias per extra position.

| Size | Parameters | Layers | Width | Heads | Peak learning rate | Reference padded tokens |
|---|---:|---:|---:|---:|---:|---:|
| `100m` (default) | 114.2M | 16 | 768 | 12 | 0.0003 | Original hardware defaults |
| `200m` | 202.6M | 16 | 1,024 | 16 | 0.0003 | 49,152 |
| `400m` | 404.2M | 32 | 1,024 | 16 | 0.0003 | 30,720 |
| `600m` | 631.0M | 32 | 1,280 | 20 | 0.0003 | 24,576 |
| `1b` | 1,021.6M | 36 | 1,536 | 24 | 0.0001 | 15,360 |

The Anvil memory scan for each larger model starts from a range around its H200 reference batch. The 1B runs at 768 and 1,024 stopped with non-finite gradient norms at a peak rate of 0.0003. Both repeated trials completed at 0.0001. Check loss and gradients through warmup on the actual schedule. The trials do not establish full-run stability.

**Where the settings take effect.** Step 1 passes `--context` to `uniref.py` before cropping. Step 2 passes `--model-size` to `cohort.py` when building the calibration pack. Training, evaluation and restart then use the saved choices. To change only the model size, reuse the pool, catalog and screen from the same revision and context, with fresh calibration, production and run directories. Changing context requires a fresh pool and screen. The downloaded Parquet cache can be reused. A 512-residue pack cannot recover discarded residues. If you have existing packs, their paths remain valid. Missing size and context fields default to `100m` and 512.

## Running on Anvil

Budget **1,000 GPU-hours** across calibration (20), training (800), evaluation (120) and recovery (60). Start with [calibration](#3-find-the-batch-size-that-fits-and-the-batch-size-that-runs-fastest) if you already have a compatible calibration pack. The full workflow starts at step 1. Submitting the training pair is a separate action in step 5.

Use **BF16** for both arms. At 147,456 padded tokens per update on a single H200, [compiled BF16](https://huggingface.co/MichelNivard/RichPLM-5M-H200-147k) reached 2.592048 nats per masked residue after 5M proteins. FP8 reached 2.599959 with 16.1% higher throughput. This was an MLM-only comparison. The cluster sweep measures both arms on the allocated GPUs before freezing production settings.

The [Anvil architecture guide](https://docs.rcac.purdue.edu/userguides/anvil/architecture/) lists four 80 GB H100s per Anvil AI node. The launcher defaults to `ai`. If your allocation provides H200s on another partition, set `ANVIL_PARTITION` to that partition throughout the run. Check `showpartitions`, `sfeatures` and `mybalance` on the login node. The training code uses the GPU model detected on the compute node.

## Matched experiment

All arms learn masked amino acids. The optional arms test the distance objectives and the two token objectives separately. Each update averages the active terms with equal coefficients. Every term is active from the first update of its arm.

| Arm | Active terms | Weight per term | Launch condition |
|---|---|---:|---|
| `mlm` | MLM | 1 | Primary |
| `joint` (v9) | MLM, 3Di, CS219 and both log-distance terms | 1/5 | Primary by default |
| `joint` (v10) | The five v9 terms plus AA and 3Di profile KL | 1/7 | Replaces v9 only when explicitly selected during preparation |
| `distance` | MLM and both log-distance terms | 1/3 | Both primary runs finish in ≤200 GPU-hours **each** |
| `tokens` | MLM, 3Di and CS219 | 1/3 | All three earlier runs finish in ≤200 GPU-hours **each** |

MLM selects 15% of positions for mask/random/keep corruption. The 3Di and CS219 heads predict all defined states, including at visible positions. Ignore undefined 3Di (20), CS219 ANY (219) and padding independently. State zero is valid in both alphabets. The pLDDT cutoff affects only geometry. The distance head predicts a single symmetric Cα map per crop. The global log-distance target keeps its 64 Å cap. Predictions remain uncapped. The long-range log-distance target uses the original distance.

| Distance term | Squared error | Eligible pairs |
|---|---|---|
| `distance_global` | (log(1 + predicted Å) − log(1 + min(true Å, 64)))² | Every confident pair with i < j |
| `distance_long` | (log(1 + predicted Å) − log(1 + true Å))² | Sequence separation ≥24 |

For a true distance of 120 Å between positions at least 24 residues apart, the two terms use targets of 64 Å and 120 Å respectively. Each term averages over eligible pairs within each crop and then over eligible crops. The previous long-range loss in linear distance units has been removed from every training path. [Matched A100 results and H200 precision comparison](EXPERIMENT.md#evidence-from-the-5m-runs)

**The same backbone in every arm.** Within a run, all arms instantiate the selected bidirectional Transformer and the same heads. Attention heads have width 64. Each layer has a feed-forward network four times the encoder width, with pre-layer normalization, learned positions and a single residual stream. The control activates only the amino-acid classifier. The joint arm activates all objectives from the first update.

Every arm makes one pass over the same frozen training proteins, crops, batches and amino-acid masks. Slurm time limits govern checkpointing. Step 7 produces the validation MLM curves, paired external benchmarks and optional GPU-hour table.

**Why five losses?** In the [5M A100 comparison](https://huggingface.co/MichelNivard/RichPLM-Pilot-5M-PSSM-no-linear), adding both profiles changed masked validation loss by +0.00153 nats per residue (paired 95% interval −0.00083 to +0.00398). The incremental benefit was uncertain at that endpoint. Start with the simpler five-term objective.

**Upgrading an existing experiment.** Reuse verified Parquet files, compatible candidate pools and screens for unchanged sources and settings. New packs declare `joint_loss_version`. An older UniRef30 calibration pack without this field defaults to v9 even if it contains profiles. A frozen v10 production plan stays v10. To change objectives, use fresh pack and run directories, recalibrate and train from scratch. Use the original code and files to resume historical runs. Earlier objectives with a linear distance loss are incompatible with v9 and v10.

## 1. Prepare the external tests and candidate pool on CPU

Use Python 3.12, curl, a recent MMseqs2 on PATH and local SSD or shared scratch. The pinned [build manifest](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/blob/c64a42115b909f2b8b100c0d8c72cdf97f54c886/build/manifest.json) lists 13,907,411 published rows in 157 verified shards (49.5 GB). Allow 9 bytes per retained residue for each packed copy and 44 bytes per retained protein for candidate pool keys, plus indexes, full-length FASTA and MMseqs2 scratch. The dataset already includes both labels, coordinates and confidence.

```bash
git clone https://github.com/MichelNivard/RichPLM-Pilot.git
cd RichPLM-Pilot
python3.12 -m venv .venv-prep
source .venv-prep/bin/activate
python -m pip install -r requirements-prep.txt -r requirements-external.txt
mmseqs version

revision=c64a42115b909f2b8b100c0d8c72cdf97f54c886
size=${size:-100m}
context=${context:-512}
tag=$revision-v9-$size-c$context
work=$PWD/work/$tag
catalog=$work/benchmarks
pool=$work/pool
screen=$work/screen
cal=$work/calibration-pack
runs=$PWD/runs/$tag
mkdir -p "$runs" "$work"
python benchmarks.py "$work/downloads" "$catalog"
python uniref.py "$PWD/work/parquet" "$pool" --revision "$revision" --context "$context"
python screen.py "$pool" "$catalog" "$screen" --threads 8
python external.py sequence-baseline "$catalog" "$runs/ec-sequence.json" --threads 8
```

**To use a larger upload**, use one 40-character dataset commit for the entire experiment. For example, [this later snapshot](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/blob/baac02074d74558ba966f6f2b93b59044912424b/build/manifest.json) has 23,375,597 verified rows in 269 shards. Set `revision=baac02074d74558ba966f6f2b93b59044912424b` in place of the step 1 revision to use it. The loader reads only verified shards listed by that commit, checks their SHA-256 and row counts, and ignores audit tables and pending uploads. Rerun an interrupted preparation command to reuse cached downloads. To include a later upload, change `revision` before setting the paths and repeat from step 1 with fresh outputs. There is no 15M ceiling. The maximum is the entire eligible, screened training split available at that revision. For a small wiring check use `--max-shards 1` on `uniref.py` with fresh paths. Limited shards are unsuitable for estimating population coverage.

The source publishes a single collection. We deduplicate full sequences, exclude noncanonical chains and chains shorter than 30, and assign validation and test by stable full-sequence hash (about one in 10,000 each). Every track uses the same deterministic crop up to the selected context. The external screen uses full chains. It excludes exact matches and MMseqs2 hits with ≥30% identity covering ≥80% of both chains against all four external test panels. Short shared domains can escape this screen.

## 2. Build the calibration pack

```bash
python cohort.py "$pool" "$screen" "$cal" --calibration-size 100000 --model-size "$size"
calgeo=$cal/geometry
```

This chooses up to 100,000 eligible proteins in a seeded random order. The pack includes the CS219 track and a `geometry/` directory. Cα coordinates are centered and stored in float16. Both endpoints must have pLDDT ≥70 for a distance label. Crops with fewer than two confident residues still contribute sequence, 3Di and CS219 targets.

## 3. Find the batch size that fits and the batch size that runs fastest

On the cluster, load the site's CUDA-enabled PyTorch 2.5–2.x module or environment, then create the training venv with that Python. The commands below assume preparation and training share the same project directory. Workstation transfer instructions follow step 4.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt -r requirements-external.txt
account=YOUR_SLURM_ACCOUNT
export ANVIL_PARTITION="${ANVIL_PARTITION:-ai}"
unset LAYOUTS PADDED_TOKENS
bash submit.sh legacy calibrate "$account" "$cal" "$calgeo" "$runs"
squeue -u "$USER"
```

To check initial gradient magnitudes on the CPU, optionally run `python check_scale.py "$cal" --padded-tokens 1024` in the training environment before submission. With v10, joint calibration includes both profile losses and their data transfers. MLM reads no profile payloads.

This submits **only the four calibration jobs**. The single-GPU scan runs first. The three confirmation jobs can start independently after it succeeds. A fresh `$runs/calibrate` directory prevents a second submission from spending the budget again. Setting `LAYOUTS` explicitly opts into the fixed-batch comparison described below.

| Job | GPUs | Maximum wall minutes | Maximum GPU-minutes |
|---|---:|---:|---:|
| Scan joint training in eager and compiled modes | 1 | 210 | 210 |
| Confirm the selected batch on joint and MLM | 1 | 90 | 90 |
| Test scaling and confirm both arms | 2 | 130 | 260 |
| Test scaling and confirm both arms | 4 | 130 | 520 |
| **Total** | | | **1,080 (18 GPU-hours)** |

Two of the 20 calibration GPU-hours stay in reserve. Jobs exit when their trials finish. The launcher records job IDs, GPU counts and wall minutes in `$runs/calibrate/submissions.tsv`.

1. **Find what fits.** At the default size and context, the joint arm tries 4,096, 8,192, 16,384, 32,768, 65,536, 98,304 and 147,456 padded tokens **per GPU** in each mode. Each trial starts a fresh process. For larger models, the scan tries ¼, ½, ¾, 1, 1¼, 1½ and 2 times the reference batch, rounded to whole crops per GPU. Two batches of real maximum-length crops stress memory, including a second update with AdamW state allocated. A CUDA out-of-memory error ends the search for larger batches in that mode. Other failures are reported separately.
2. **Find what runs fastest.** The single-GPU scan budgets 14 minutes per trial. After the first ten steps, measure actual residues processed per second on the usual mix of lengths, excluding padding. Require at least 60 seconds of measurements and peak PyTorch reserved memory ≤90% of device capacity on every GPU. The margin leaves room for variation and memory used outside PyTorch. The largest tested batch is a lower bound on what fits if the scan never exhausts memory.
3. **Check scaling and confirm.** For each mode, the two- and four-GPU jobs test up to two safe sizes from the scan, including the size nearest to preserving the single-GPU global batch. For each GPU count, consider settings reaching at least 95% of the best safe joint throughput per GPU. On H200, prefer compiled BF16 at 147,456 padded tokens per GPU if it qualifies. Otherwise prefer the smallest qualifying global batch. Confirm the selected setting separately for joint and MLM, allowing 44 minutes per arm on one GPU and 29 minutes per arm on two or four. All slots include startup. Calibration weights are discarded.

When all four jobs have finished, run the report.

```bash
python sweep.py report "$runs/calibrate"
```

The report shows the largest completed batch, largest batch with 10% memory headroom and fastest safe batch for each single-GPU mode. It also lists the confirmed pairs. Open `$runs/calibrate/trials.csv` for per-GPU and global batch sizes, throughput, peak memory, startup estimates and failed attempts. If a stage fails, check its own `trials.csv` and the trial's `train.log`. Step 4 requires all stages to finish and at least one configuration to pass on both arms. Check billed time before scheduling any retries.

**Training uses native PyTorch.** Both arms use CUDA BF16 autocast, fused AdamW and, for multi-GPU jobs, DistributedDataParallel with NCCL. Within each length bucket the trainer groups training examples into 16-residue bands to reduce padding, with shuffled batch order and randomized partial batches. Validation retains the original grouping and fixed masks. On H100 and H200, compiled trials use [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) with dynamic shapes for the repeated transformer blocks. Attention uses PyTorch scaled dot-product attention. Heads, losses, distributed reductions and evaluation stay eager. Production follows the calibration manifest. Keep the PyTorch and CUDA environment consistent.

**Interpreting the batch size.** In `train.py` and the production manifest, the token budget is global. For example, 147,456 tokens per GPU across two GPUs is 294,912 per update. A local `100m` run without a production plan or calibration flag defaults to compiled BF16 at 147,456 tokens per H200. The same preset uses 98,304 global tokens and eager execution on other hardware. Larger presets use the reference token count in the table as a global limit for unplanned runs. Use `--padded-tokens` and `--compile` or `--no-compile` to override those local settings. Production enforces the measured GPU model, GPU count, batch size and compilation setting.

**Fixed-batch alternative.** To reproduce a known configuration in a fresh run directory, replace `unset LAYOUTS PADDED_TOKENS` above with `export LAYOUTS="1 1-compiled" PADDED_TOKENS=32768`. A plain GPU count selects eager execution and the `-compiled` suffix selects compiled execution. The batch size is global, shared across the requested layouts. With `PADDED_TOKENS` unset, fixed-batch calibration uses the reference global batch for larger models. For `100m` it uses 147,456 tokens on H200, 32,768 on H100 and 8,192 on other GPUs. This path skips the automatic memory scan. It can reserve the full 20 calibration GPU-hours. Keep `LAYOUTS` unset for the recommended sweep.

**Anvil wall time and billing.** The launcher requests six CPU cores and 48 GB host memory per GPU. The two primary jobs can run concurrently. At the full 400 GPU-hours per arm and a 48-hour job limit, the reservations are as follows.

| GPUs per arm | GPUs in use if both run | Running time per arm at 400 GPU-hours | Reservations per arm at the 48 h limit |
|---:|---:|---:|---|
| 1 | 2 | 400 h (16 d 16 h) | 8 × 48 h + 16 h |
| 2 | 4 | 200 h (8 d 8 h) | 4 × 48 h + 8 h |
| 4 | 8 | 100 h (4 d 4 h) | 2 × 48 h + 4 h |

These times exclude queue waits. Larger requests may wait longer and can process fewer residues per billed GPU-hour. Slurm chooses job placement. Check the [partition limits and accounting rules](https://docs.rcac.purdue.edu/userguides/anvil/jobs/) and set a queue-delay assumption in step 4 if needed. When starting a new shell, restore the same partition and account.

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
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate"
python - "$pack" "$geo" <<'PYCODE'
import json, sys
from pathlib import Path
pack, geo = [json.loads((Path(p) / "manifest.json").read_text()) for p in sys.argv[1:]]
print("Model and context", pack.get("model_size", "100m"), pack.get("max_length", 512))
print("Frozen training split", pack["splits"]["train"])
print("Selection and calibration", pack["selection"])
print("Actual coordinate coverage", geo["coverage"])
print("Joint loss version", pack["joint_loss_version"])
PYCODE
```

For each confirmed configuration, the planner takes the **slower arm's nonpadding residues per GPU-second**. It selects the smallest global batch within 5% of the best rate, breaking ties by shorter projected calendar time. This preserves more optimizer updates when larger batches give little extra speed. With `--wall-days`, it first keeps the configurations that fit the largest shared cohort before the deadline.

For the chosen configuration, each arm has a 400 GPU-hour ceiling. The planner reserves the observed startup overhead for each segment and discounts steady throughput by 10%. The slower arm limits how many proteins fit in one pass, up to the whole eligible pool. All arms inherit the same frozen rows, global batch, GPU count and compilation setting.

Check `$pack/calibration.csv` for the two selected rows and projected cost of processing the full eligible pool. The production `manifest.json` records the selected cohort, exact number of optimizer updates per pass, rates and projected hours for each confirmed alternative. Projections exclude evaluation.

**If you have a deadline**, use this command *in place of* the first `cohort.py` production command above. The example allows 14 calendar days from training submission and assumes 12 hours in queue before each segment on the critical path. Substitute estimates from your allocation. Calibration, CPU staging, optional runs and downstream evaluation take additional time. The assumed wait is a scenario input. Slurm controls the actual start times.

```bash
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate" \
    --wall-days 14 --queue-hours-per-job 12 --chunk-hours 48
```

The planner accounts for each queue entry and can reduce the cohort equally for both arms if the deadline binds. Use `--chunk-hours 24` if shorter requests get better backfill on your allocation. The launcher reads the chosen segment length and GPU count from the manifest. For a sensitivity analysis use a fresh output directory for each candidate plan.

**Preparing on a workstation.** Use the same code revision on both machines. Transfer the calibration pack including its geometry before step 3. Return the sweep records and throughput logs to the workstation. Transfer the finished production pack, external catalog and EC baseline before step 5. Only the preparation machine needs the candidate pool and Parquet cache. Replace the destination in the following workstation commands.

```bash
server=USER@CLUSTER
project=/path/to/shared/RichPLM-Pilot
ssh "$server" "mkdir -p '$project/work/$tag' '$project/runs/$tag'"
git archive HEAD | ssh "$server" "tar -x -C '$project'"
rsync -a --partial --exclude=identity.sqlite "$cal" "$server:$project/work/$tag/"
# After calibration on the server:
rsync -a --include='*/' --include=sweep.json --include=done.json --include=trials.csv --include=submissions.tsv --include=layouts.txt --include=calibration.json --include=steps.jsonl --exclude='*' "$server:$project/runs/$tag/calibrate/" "$runs/calibrate/"
# After step 4 on the workstation:
rsync -a --partial --exclude=identity.sqlite "$pack" "$catalog" "$server:$project/work/$tag/"
rsync -a "$runs/ec-sequence.json" "$server:$project/runs/$tag/"
```

In a new server shell, set the same `revision`, `size`, `context` and Slurm `account` as above, then restore the paths from the project root.

```bash
size=${size:-100m}
context=${context:-512}
tag=$revision-v9-$size-c$context
work=$PWD/work/$tag
runs=$PWD/runs/$tag
catalog=$work/benchmarks
cal=$work/calibration-pack
calgeo=$cal/geometry
pack=$work/production-pack
geo=$pack/geometry
```

### Optional v10 profile supervision

Skip this section for the default five losses. To train with seven losses, substitute `v10` for `v9` in the tag **before step 1**, including in the workstation transfer commands. Reuse an existing compatible pool and screen by pointing `pool` and `screen` to them. The pool must have `profile_keys.bin` for every split. Keep the same companion snapshot for calibration and production.

In step 2, replace the calibration pack commands with the following.

```bash
profiles=$work/profiles
python profiles.py "$profiles"
python cohort.py "$pool" "$screen" "$cal" --calibration-size 100000 --model-size "$size" --profiles "$profiles"
calgeo=$cal/geometry
```

Run step 3 as written. In step 4, set `pack` and `geo` as shown there and replace the production pack command with the following. Include the same `--profiles "$profiles"` argument if using the deadline variant. Training and evaluation read the selected protocol from the pack.

```bash
python cohort.py "$pool" "$screen" "$pack" --calibration "$runs/calibrate" --profiles "$profiles"
```

**Pin the profiles once.** `profiles.py` resolves the companion commit once, records it in `revision.txt` and reuses it on restart. For an exact repeat, supply `--revision` with the recorded 40-character companion commit. This is a different repository from the base. The downloader verifies checksums and skips shards certified to have no positions at depth ≥2 in either alphabet. Check the reported build status. A snapshot marked `building` supplies partial supervision. Choose a fresh directory to include later uploads. An existing local companion snapshot or verified reordered export with `build/manifest.json` and `data/` can also be used directly.

**Extra storage.** For each selected pack, add 16 bytes per protein for pointers and 24 bytes per cropped residue for each profile track with any usable label in that crop. The maximum extra payload is 48 GB per billion residues. Only calibration and production packs receive these tracks. The companion Parquet cache stays on the preparation machine.

The CPU join matches the original UniRef30 key, verifies the representative accession, full length and sequence SHA-256, then applies the exact base crop. The datasets can be in different orders. Check the printed coverage by split and alphabet. `eligible` counts residue positions with support ≥2, and `variable` counts those with multiple positive probability bins. The packer fails if an entire training profile task has no usable labels. The external screen applies to representatives. The profile dataset does not identify individual contributors for independent screening.

The [companion dataset](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) supplies Henikoff-weighted AA and 3Di frequencies from existing UniRef30 alignments. These frequencies describe variation among homologues. They cannot establish which conformations a single protein adopts. Two independent heads predict all 20 probabilities for each alphabet, including at visible and conserved positions. For a visible leucine with 55% leucine, 30% isoleucine and 15% valine in the alignment, copying the input misses 45% of the probability mass.

**Profile reliability.** For each alphabet, use the per-residue contributor count from `aa_support` or `three_di_support`. Zero or one contributor gets weight zero. Otherwise the weight is `(n - 1) / (n + 3)`. Support of 2, 5 and 17 gives weights 0.20, 0.50 and 0.80. Each head averages forward KL divergence in nats using the sum of its own weights across the global batch. When no eligible labels exist its term contributes zero, with the other coefficients unchanged. The relative weights give better-supported columns more say. They never remove a protein from the cohort. Whole-protein `n_members` and `n_matched` check the upper bounds on support.

## 5. Train and evaluate the matched arms

```bash
source .venv/bin/activate
export TRAIN_PASSES=1
bash submit.sh legacy train "$account" "$pack" "$geo" "$runs"
# Optional. Keep this foreground monitor running in a persistent shell.
bash submit.sh legacy follow "$account" "$pack" "$geo" "$runs"
```

`train` submits the primary pair. `follow` checks Slurm every five minutes from the submission host and requests no GPU while waiting. Run it once after submission to enable both conditional arms. If the shell disconnects, restart `follow`. For a single decision, use `bash submit.sh legacy extend "$account" "$pack" "$geo" "$runs"` after the primary pair and again after `distance`.

The monitor waits for the registered jobs to settle, verifies the final checkpoints against the production manifest, and sums elapsed seconds × allocated GPUs from `sacct`, including failed attempts recorded in the ledgers. For example, 50 hours on four GPUs counts as 200 GPU-hours. A missing accounting row blocks submission. Resolve failed or incomplete runs before restarting the monitor. The decision records are saved in `$runs/accounting-*.psv`. Training can spend at most 400 GPU-hours each on the two primary arms. If both finish within 200 each, `distance` can use up to 400. If it also finishes within 200, `tokens` can use up to 200. A slower run never triggers a shorter training pass for another arm.

Once the selected training chains have finished, submit each evaluation stage once. The launcher includes every completed optional arm.

```bash
bash submit.sh legacy valid "$account" "$pack" "$geo" "$runs"
# After validation completes
for arm in joint distance tokens; do
    if [[ -f "$runs/train/$arm/final.pt" ]]; then
        python compare.py "$runs/valid/mlm" "$runs/valid/$arm"
    fi
done
# Once the analysis is fixed
bash submit.sh legacy test "$account" "$pack" "$geo" "$runs"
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

**Does the optional v10 AA profile head learn more than copying?** See `native_profiles.aa_visible` in `$runs/valid/joint/summary.json`. On unselected visible sites the target alternative mass is one minus the profile probability on the representative amino acid. Compare the model's weighted mean absolute error (`model_mae`) with always predicting zero alternative mass (`copy_mae`). Lower is better. Also check the signed difference between predicted and true mean alternative mass. The two `kl_nats` fields score the full 20-state distributions at all eligible positions. A missing diagnostic means the held-out split had no support for it. These are joint-head diagnostics. The matched validation curves still use only MLM.

**Reading the auxiliary results.** Joint training logs record `cs219` and `cs219_labels` alongside `3di` and `3di_labels`. Only v10 also records `aa_profile` and `three_di_profile` KL, each with `_labels` and `_weight` counts. Internal evaluation fits fresh linear 3Di and CS219 probes to each frozen encoder. The per-arm `summary.json` reports macro accuracies, a global majority baseline, an amino-acid lookup fitted on training labels and the gain over that lookup for each alphabet. `compare.py` reports paired intervals for the probes. On a first-shard diagnostic, amino-acid identity alone predicted the CS219 state with 69.3% mean per-protein accuracy. The gain over that baseline helps assess what context adds. [Diagnostic details](EXPERIMENT.md#verification-on-uniref30afdb)

The allocation curves compare only validation MLM loss.

## 6. Run external validation

With training complete and the CPU sequence baseline in place, run the following from the project root. Each arm gets two internal jobs and four external tasks. The primary pair gets eight hours per job (96 GPU-hours together). Each completed optional arm gets two hours per job (12 GPU-hours each). Each external array runs up to two tasks concurrently. These are reservation limits. Check actual time and remaining budget before retrying a timed-out task.

```bash
export CATALOG="$catalog"
bash submit.sh legacy external "$account" "$pack" "$geo" "$runs"
# After the arrays finish, run step 7.
```

| Task | Readout |
|---|---|
| ProteinGym single substitutions | Within-assay Spearman correlation with experimental measurements. Aggregate by protein within functional category, then average categories. Paired intervals resample proteins. Report full context, one-window and multi-window cases separately, plus full-context activity assays. |
| CLEAN New-392 enzyme function | Cosine nearest reference in frozen embedding space. Score shared exact EC and three-level EC labels and compare to the closest aligned sequence. Report by closest-reference identity and length. |
| DeepLoc 2.0 localization | Fit eight prespecified one-vs-rest logistic classifiers on the published training set and score the shared HPA compartments by macro and class-specific average precision. |
| TAPE remote homology | Rank training fold centroids by cosine similarity. Report top-1 and top-5 fold accuracy separately for the family, superfamily and fold holdouts. |

**ProteinGym coverage.** The catalog audits all 217 published substitution assays and all 696,311 measured single substitutions. Its scoring panel contains 145 human, other eukaryotic and selected microbial assays. It excludes viral, selected host-interaction and other out-of-panel assays. With the default 512 residues, the full-context panel contains 113 assays and 271,730 measurements, including 23 activity assays. Another 20 assays use a single window covering all assayed sites, and 12 use multiple windows. For larger contexts the scoring job recomputes these groups from the checkpoint. The shared catalog retains the original 512-residue labels. Both arms use identical wild-type context. Each masked position is evaluated once per sequence/window within an arm and supplies all measured alternatives. The saved results are aggregate assay correlations. `assays.tsv` gives the eligibility decision and length for every assay.

**Embedding coverage.** Training and test proteins with noncanonical residues are counted separately in the catalog manifest. The canonical EC test set has 391 proteins, the HPA test set has 1,717, and TAPE has 718 fold-holdout examples. Exact copies of a task's test sequences are removed from its labelled reference set. Longer proteins are tiled with overlapping context and each residue is counted once when pooling. Full-context and windowed results are reported separately. Embeddings are cached by checkpoint and catalog. Completed blocks survive interruption. External inference uses bfloat16 weights on compatible CUDA devices and float32 on CPU. These readouts measure transfer to held-out labels. A gain in experimental stability can still reflect better learned structure.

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

The interim report goes to `$runs/allocation-curves/` and includes shared exposures available so far. Curves use validation data only. Training losses in `steps.jsonl` remain useful to diagnose optimization. A completed run with only final `valid/` evaluations supplies the final validation point. Reconstructing its trajectory requires the intermediate weights.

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

## Offline checks

With the preparation, training and external requirements installed, run the following CPU checks. The external test also needs MMseqs2 on PATH. It uses a small fixture and simulated throughput to exercise the screen, cohort sizing and four comparisons.

```bash
python -m unittest discover -v
python smoke_sweep.py
python smoke_v5.py
python smoke.py
python smoke_external.py
python smoke_parallel.py --math-only
```

For the optional v10 workflow, also run `python smoke_profiles.py`. Where local process-group sockets are available, run `python smoke_parallel.py` without `--math-only` for the two-process Gloo test. Check actual GPU memory, compilation and NCCL scaling during calibration.

## Data attribution

The [UniRef30–AFDB dataset card](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca) lists CC BY-SA 4.0, source licences, citations and the precision of the Foldcomp-derived coordinates and confidence scores. Cite UniClust/UniRef30, HH-suite, AlphaFold DB, Foldcomp and Foldseek. For v10, also see the [profile dataset card](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles) for alignment projection, Henikoff weights, quantization and attribution. [Purdue Anvil AI](https://support.access-ci.org/documentation/resources/anvil-ai)

For historical runs, `prepare.py` and `pack.py` retain the [ProstT5 paired records](https://huggingface.co/datasets/Rostlab/ProstT5Dataset/tree/a35fbb7dc26c2e00225098b55153044d76ebff4e) and [coordinate deposit](https://zenodo.org/records/14361626) workflow. Those packs use their original four-loss protocol for new runs. Use the matching source revision to resume earlier checkpoints.

External evaluations use [ProteinGym v1.3](https://zenodo.org/records/15293562), [CLEAN](https://github.com/tttianhao/CLEAN), [DeepLoc 2.0](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) and [TAPE](https://github.com/songlab-cal/tape). The pipeline downloads data from their publishers and records digests. Cite the corresponding datasets when reporting results.
