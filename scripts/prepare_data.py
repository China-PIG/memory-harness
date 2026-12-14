"""Download official ALFWorld data archives, extracting train/valid_seen only.
Uses new directory; never overwrites existing dataset assets. No expert trajectory is delivered to agent.
"""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URLS = (
    "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip",
    "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip",
)


def import_archive(archive, out):
    """Import only the two required regular files. Never unpack links, owners or permissions."""
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts or "\\" in member.name:
                    continue
                if path.name not in ("traj_data.json", "game.tw-pddl"):
                    continue
                if "json_2.1.1" not in path.parts:
                    continue
                parts = path.parts[path.parts.index("json_2.1.1") :]
                if len(parts) < 4 or parts[1] not in ("train", "valid_seen"):
                    continue
                dest = stage.joinpath(*parts)
                if not dest.resolve().is_relative_to(stage):
                    raise ValueError("invalid path")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)
        for split in ("train", "valid_seen"):
            if not any(
                p.with_name("traj_data.json").is_file()
                for p in (stage / "json_2.1.1" / split).rglob("game.tw-pddl")
            ):
                raise ValueError(
                    f"No paired game.tw-pddl and traj_data.json in {split}. Try the full archive."
                )
        stage.rename(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--archive")
    args = p.parse_args()
    out = Path(args.output).resolve()
    if args.archive:
        import_archive(args.archive, out)
        print("DATA READY", out)
        return
    if out.exists():
        raise SystemExit(
            "Refusing existing destination. Use a new directory or existing prepared data with manifest command."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        stage = tmp / "dataset"
        stage.mkdir()
        receipts = []
        for i, url in enumerate(URLS):
            archive = tmp / f"{i}.zip"
            print("Downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=300) as response, archive.open("wb") as f:
                shutil.copyfileobj(response, f)
            h = hashlib.sha256()
            with archive.open("rb") as f:
                for b in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(b)
            extracted = 0
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    parts = Path(name).parts
                    if not parts or name.endswith("/") or name.startswith("/") or ".." in parts:
                        continue
                    # Official config uses json_2.1.1. Some release archives carry an outer directory.
                    indexes = [j for j, x in enumerate(parts) if x in ("train", "valid_seen")]
                    if not indexes or indexes[0] == 0:
                        continue
                    j = indexes[0]
                    if parts[j - 1] not in ("json_2.1.1", "json_2.1.3"):
                        continue
                    # Only the two files needed for manifest / TextWorld game loader.
                    if parts[-1] not in ("traj_data.json", "game.tw-pddl"):
                        continue
                    dest = stage / "json_2.1.1" / Path(*parts[j:])
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    data = z.read(name)
                    if dest.exists() and dest.read_bytes() != data:
                        raise ValueError(f"Conflicting archive members: {dest.relative_to(stage)}")
                    if not dest.exists():
                        dest.write_bytes(data)
                        extracted += 1
            receipts.append(dict(url=url, sha256=h.hexdigest(), extracted_files=extracted))
            print(receipts[-1], flush=True)
        for split in ("train", "valid_seen"):
            r = stage / "json_2.1.1" / split
            if not r.is_dir() or not any(r.rglob("game.tw-pddl")) or not any(r.rglob("traj_data.json")):
                raise ValueError(f"Expected official archive layout not found: {split}")
        (stage / "download_receipt.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
        stage.rename(out)
    print("DATA READY", out)


if __name__ == "__main__":
    main()
