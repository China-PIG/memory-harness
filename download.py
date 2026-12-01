"""Fetch verified 2 MiB assets through a blobless Git clone; no extra packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ARCHIVE_SHA = '06a62d1b203ec23cd96207ff3d062c0df7ac992d46ce58afec14e5d5a377d5a5'
ARCHIVE_SIZE = 81813937


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def valid(path, size, sha):
    return path.is_file() and path.stat().st_size == size and digest(path) == sha


def download(repo, out, attempts=5, delay=5):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    manifest = json.loads(subprocess.check_output(['git', '-C', str(repo), 'show', 'HEAD:manifest.json']))
    if manifest['sha256'] != ARCHIVE_SHA or manifest['size'] != ARCHIVE_SIZE:
        raise ValueError('Unexpected archive version')
    out.mkdir(parents=True, exist_ok=True)
    archive = out/'longmemeval-offline-assets.zip'
    if valid(archive, ARCHIVE_SIZE, ARCHIVE_SHA):
        print('Archive already verified:', archive, flush=True)
        return archive
    if sum(p['size'] for p in manifest['parts']) != ARCHIVE_SIZE:
        raise ValueError('Invalid part sizes')
    for index, part in enumerate(manifest['parts']):
        if part['path'] != f'chunks/part-{index:03d}':
            raise ValueError('Unexpected part name/order')
        target = out/part['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if valid(target, part['size'], part['sha256']):
            print(f"Cached {index+1}/{len(manifest['parts'])}", flush=True)
            continue
        temporary = target.with_suffix('.tmp')
        for attempt in range(attempts):
            print(f"Downloading {index+1}/{len(manifest['parts'])}, attempt {attempt+1}/{attempts}", flush=True)
            try:
                with temporary.open('wb') as output:
                    result = subprocess.run(['git', '-C', str(repo), 'show', 'HEAD:'+part['path']],
                        stdout=output, timeout=600, check=False)
                if result.returncode != 0 or not valid(temporary, part['size'], part['sha256']):
                    raise RuntimeError('Git transfer or chunk checksum failed')
                os.replace(temporary, target)
                break
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if attempt+1 == attempts:
                    raise RuntimeError('Chunk failed; rerun the SAME command to keep all verified chunks') from exc
                print(str(exc), flush=True)
                time.sleep(delay)
            finally:
                temporary.unlink(missing_ok=True)
    temporary = archive.with_suffix('.assembling')
    with temporary.open('wb') as output:
        for part in manifest['parts']:
            with (out/part['path']).open('rb') as source:
                for block in iter(lambda: source.read(1<<20), b''):
                    output.write(block)
    if not valid(temporary, ARCHIVE_SIZE, ARCHIVE_SHA):
        raise ValueError('Assembled archive SHA-256 differs')
    os.replace(temporary, archive)
    print('Archive verified:', archive, flush=True)
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    download(args.repo, args.out)
