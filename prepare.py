"""One-command local CPU build from the published ProstT5 files."""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/records/14361626/files/prosst5_PDBs.tar.gz?download=1"
MD5 = "751982fd25a46a4383efb8fecfc8d832"


def database(root, split):
    names = {
        "train": ("train",),
        "valid": ("val", "valid", "validation", "dev"),
        "test": ("test",),
    }[split]
    found = []
    for ix in root.rglob("*.index"):
        path = ix.with_suffix("")
        if not path.is_file() or not any(
            any(n in part.lower() for n in names) for part in ix.relative_to(root).parts
        ):
            continue
        with path.open("rb") as f:
            if f.read(4) == b"FCMP":
                found.append(path)
    if len(found) != 1:
        raise ValueError(
            f"expected one {split} Foldcomp DB, found {found}; supply explicit prefixes to geometry.py"
        )
    return found[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--cap", type=int, default=5_000_000)
    p.add_argument(
        "--keep-train",
        type=float,
        default=1.0,
        help="fraction of source training structures to try (default: all)",
    )
    p.add_argument("--tokens-only", action="store_true")
    p.add_argument("--pack", type=Path, help="join coordinates to an existing selected pack")
    p.add_argument(
        "--screen-fasta",
        action="store_true",
        help="prepare a candidate pool with full training chains",
    )
    args = p.parse_args()
    if not 1000 <= args.cap <= 15_000_000 or not 0 < args.keep_train <= 1:
        p.error("cap must be 1,000..15,000,000 and keep-train in (0,1]")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    pack = (
        args.pack.resolve()
        if args.pack
        else work / (f"pool-{args.cap}" if args.screen_fasta else f"pack-{args.cap}")
    )
    if args.pack and not (pack / "manifest.json").is_file():
        p.error("--pack must name a completed pack")

    def run(script, *params):
        subprocess.run(
            [sys.executable, str(HERE / (script + ".py")), *map(str, params)],
            check=True,
        )

    if not (pack / "manifest.json").is_file():
        run("fetch", work / "parquet")
        run(
            "pack",
            work / "parquet",
            pack,
            "--cap",
            args.cap,
            *(["--screen-fasta"] if args.screen_fasta else []),
        )
    if args.tokens_only:
        print(pack)
        return
    geo = work / f"geometry-{pack.name if args.pack else args.cap}-{args.keep_train:g}-v2"
    if (geo / "manifest.json").is_file():
        from fetch import sha256

        if json.loads((geo / "manifest.json").read_text())["pack_sha256"] != sha256(
            pack / "manifest.json"
        ):
            raise ValueError("existing geometry refers to another token pack")
        print(pack, geo)
        return
    archive = work / "prosst5_PDBs.tar.gz"
    extracted = work / "coordinates"
    if not (extracted / "EXTRACTED").is_file():
        if not archive.is_file():
            part = archive.with_suffix(".part")
            subprocess.run(
                ["curl", "-fLsS", "--retry", "4", "-C", "-", "-o", str(part), URL],
                check=True,
            )
        else:
            part = archive
        with part.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != MD5:
                raise ValueError(f"Zenodo MD5 mismatch: {part}")
        if part != archive:
            part.replace(archive)
        extracted.mkdir(exist_ok=True)
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                if member.isreg() or member.isdir():
                    tar.extract(member, path=extracted, filter="data")
        (extracted / "EXTRACTED").write_text(MD5 + "\n")
    params = []
    for split in ("train", "valid", "test"):
        params.extend(("--" + split + "-db", database(extracted, split)))
    run("geometry", pack, geo, "--keep-train", args.keep_train, *params)
    print(pack, geo)


if __name__ == "__main__":
    main()
