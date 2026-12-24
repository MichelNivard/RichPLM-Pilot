"""Publish completed Anvil models to one explicitly selected Hugging Face model repo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from protocol import LOSS_COUNTS, RUN_CONTEXT, loss_recipe, speedrun_settings
from uniref90 import DATASET, REVISION


def destination(api, repo, visibility, revision=None):
    info = api.model_info(repo, revision=revision, files_metadata=True)
    if info.id != repo or info.private != (visibility == "private"):
        raise ValueError(f"Expected {visibility} model repo {repo}. Check the name and visibility.")
    return info


def preflight(api, repo, visibility):
    api.auth_check(repo_id=repo, repo_type="model", write=True)
    info = destination(api, repo, visibility)
    print(f"Verified write access to {visibility} model https://huggingface.co/{repo}", flush=True)
    return info


def checked_file(folder, relative):
    path = folder / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing file or unexpected link at {path}")
    return path


def artifacts(run, size):
    """Allow only finished native checkpoints, their metrics and compact provenance."""
    from huggingface_hub import CommitOperationAdd
    import torch
    from model import Preset, checkpoint_engram_width

    expected = Preset.for_size(size, RUN_CONTEXT[size]).to_dict()
    common = None
    for k in LOSS_COUNTS:
        folder = run / str(k)
        if not (folder / "final.pt").exists():
            print(f"{size}/{k} has no final model yet. Skipping.")
            continue
        model = checked_file(run, f"{k}/final.pt")
        curve = checked_file(run, f"{k}/validation_curve.json")
        history = json.loads(curve.read_bytes())
        last = history["points"][-1]
        ck = torch.load(model, map_location="cpu", weights_only=True, mmap=True)
        sig = ck["signature"]
        step, tokens, epoch, cursor, proteins = ck["position"]
        arm, heads, weight = loss_recipe(k)
        if (not ck.get("model_state_dict") or "optimizer" in ck or ck["architecture"] != expected
                or sig["preset"] != expected or sig != history["signature"]
                or sig["losses"] != k or sig["arm"] != arm or sig["mlm_weight"] != weight
                or tuple(sig.get("foldcomp_heads", ())) != heads or sig["tokens"] != tokens
                or (epoch, cursor) != (0, step) or min(step, tokens, proteins) < 1
                or (last["step"], last["tokens"], last["proteins"]) != (step, tokens, proteins)):
            raise ValueError(f"Invalid or unfinished {size}/{k} model or validation curve")
        width = checkpoint_engram_width(ck["model_state_dict"], sig)
        if width:
            recipe = speedrun_settings(size, sig["backend"])
            if any(sig.get(key) != value for key, value in recipe.items()):
                raise ValueError(f"Unexpected Speedrun settings for {size}/{k}")
        stream = (width, sig.get("backend"), sig["pack"], sig["geo"], sig["seed"], sig["batch"],
                  sig.get("peak_lr"), ck["position"], history["mask_hash"])
        if common is not None and stream != common:
            raise ValueError("The completed arms do not share the same backbone, training data and masks")
        common = stream
        prefix = f"{size}/{k}-loss/"
        weights = CommitOperationAdd(prefix + "final.pt", model)
        digest = weights.upload_info.sha256.hex()
        meta = dict(model_size=size, context=RUN_CONTEXT[size], losses=k,
                    dataset=DATASET, dataset_revision=REVISION, signature=sig,
                    step=step, tokens=tokens, proteins=proteins, masked_nll=last["masked_nll"],
                    sha256=digest)
        yield weights
        yield CommitOperationAdd(prefix + "validation_curve.json", curve)
        yield CommitOperationAdd(prefix + "model.json", json.dumps(
            meta, sort_keys=True, indent=2, allow_nan=False).encode())
        summary = f"eval/{k}/summary.json"
        if (run / summary).is_file():
            payload = checked_file(run, summary).read_bytes()
            report = json.loads(payload)
            if (report["checkpoint_sha256"] != digest or report["losses"] != k
                    or report["pack"] != sig["pack"] or list(ck["position"]) != report["train_position"]):
                raise ValueError(f"Evaluation belongs to another checkpoint for {size}/{k}")
            yield CommitOperationAdd(prefix + "evaluation.json", payload)


def missing_files(ops, info):
    """Compare Hub LFS/Xet SHA-256 or regular Git blob IDs before and after a commit."""
    files = {f.rfilename: f for f in info.siblings or []}
    missing = []
    for op in ops:
        remote = files.get(op.path_in_repo)
        if remote is None:
            missing.append(op)
            continue
        if remote.lfs:
            same = remote.lfs.sha256 == op.upload_info.sha256.hex()
        else:
            digest = hashlib.sha1(f"blob {op.upload_info.size}\0".encode(), usedforsecurity=False)
            with op.as_file() as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            same = digest.hexdigest() == remote.blob_id
        if not same:
            raise ValueError(f"Different content at {op.path_in_repo}. Use a fresh model repository.")
    return missing


def publish(api, repo, visibility, run, size, execute=False):
    from huggingface_hub import CommitOperationAdd

    if not run.is_dir():
        raise ValueError(f"Missing run directory {run}")
    ops = list(artifacts(run.resolve(), size))
    if not ops:
        print("No final checkpoints. No Hub changes.")
        return
    info = preflight(api, repo, visibility)
    if not any(f.rfilename == "README.md" for f in info.siblings or []):
        ops.append(CommitOperationAdd("README.md", Path(__file__).with_name("MODEL_CARD.md")))
    pending = missing_files(ops, info)
    for op in pending:
        print(f"New file {op.path_in_repo} ({op.upload_info.size:,} bytes)")
    if not execute:
        print("Dry run. Add --execute to send new files.")
        return
    revision = info.sha
    if pending:
        result = api.create_commit(repo_id=repo, repo_type="model", operations=pending,
                                   parent_commit=revision, commit_message=f"Save RichPLM {size} results")
        revision = result.oid
        verified = destination(api, repo, visibility, revision)
        if missing_files(ops, verified):
            raise RuntimeError("The committed revision is missing expected files. Retry the upload.")
    receipt = dict(repo=repo, revision=revision, visibility=visibility,
                   files={op.path_in_repo: op.upload_info.sha256.hex() for op in ops})
    path = run / "hub"
    path.mkdir(exist_ok=True)
    tmp = path / "receipt.part"
    tmp.write_text(json.dumps(receipt, sort_keys=True, indent=2))
    tmp.replace(path / "receipt.json")
    print(f"Verified https://huggingface.co/{repo}/tree/{revision}/{size}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("RICHPLM_HF_REPO"))
    parser.add_argument("--visibility", choices=("public", "private"),
                        default=os.environ.get("RICHPLM_HF_VISIBILITY", "public"))
    parser.add_argument("--root", type=Path, default=Path("work/uniref90"))
    parser.add_argument("--size", choices=RUN_CONTEXT, default="100m")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify write access without uploading")
    mode.add_argument("--execute", action="store_true", help="upload new files and verify them")
    args = parser.parse_args()
    if not args.repo or "/" not in args.repo or args.visibility not in ("private", "public"):
        parser.error("set RICHPLM_HF_REPO=owner/name and choose public or private visibility")
    # Keep temporary Xet transfers off the shared credential filesystem.
    with tempfile.TemporaryDirectory(prefix="richplm-xet-") as cache:
        os.environ["HF_XET_CACHE"] = cache
        from huggingface_hub import HfApi
        api = HfApi(token=True)
        if args.check:
            return preflight(api, args.repo, args.visibility)
        publish(api, args.repo, args.visibility, args.root / args.size, args.size, args.execute)


if __name__ == "__main__":
    main()
