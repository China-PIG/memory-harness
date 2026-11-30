"""Pinned SWE-bench Verified and ReasoningBank-patched WebArena tasks.

These interactive tasks live beside the QA datasets, with a separate manifest;
they do not change the frozen LongMemEval/LoCoMo membership or QA scorers.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .benchmark_data import DATA

UPSTREAM = "ed80611788292ea739f1effd31f16c53823b8a0d"
SOURCES = {
    "swebench": {
        "dataset": "princeton-nlp/SWE-bench_Verified",
        "revision": "c104f840cc67f8b6eec6f759ebc8b2693d585d4a",
        "filename": "swebench_verified.parquet",
        "url": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/"
               "c104f840cc67f8b6eec6f759ebc8b2693d585d4a/data/test-00000-of-00001.parquet",
        "sha256": "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd",
        "count": 500,
    },
    "webarena": {
        "dataset": "ReasoningBank patched WebArena",
        "revision": UPSTREAM,
        "filename": "webarena.raw.json",
        "sha256": "90c8179ff3aae4fd8a06b46ece2d13efc323ad8dd6f783505f60f59a00d22ce3",
        "url": "https://raw.githubusercontent.com/google-research/reasoning-bank/"
               f"{UPSTREAM}/third_party/webarena/test.raw.json",
        "count": 812,
    },
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _download(path, spec):
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            with urlopen(spec["url"], timeout=120) as response:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    output.write(chunk)
            output.flush()
            if digest(pending) != spec["sha256"]:
                raise ValueError(f"Pinned source checksum mismatch: {path}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def _rows(path, benchmark):
    if benchmark == "swebench":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Install memory-harness[agent-benchmarks] to read SWE-bench") from exc
        return pq.read_table(path).to_pylist()
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(data_dir=DATA, *, download=False):
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "reasoningbank-interactive-v1", "upstream_commit": UPSTREAM, "sources": {}}
    for benchmark, spec in SOURCES.items():
        path = root / spec["filename"]
        if not path.exists() and download:
            _download(path, spec)
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Pinned source checksum mismatch: {path}")
        rows = _rows(path, benchmark)
        ids = [r["instance_id"] if benchmark == "swebench" else str(r["task_id"]) for r in rows]
        if len(rows) != spec["count"] or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid task population: {benchmark}")
        groups = Counter(r["repo"] if benchmark == "swebench" else "+".join(r["sites"]) for r in rows)
        manifest["sources"][benchmark] = dict(spec, groups=dict(sorted(groups.items())))
    target = root / "agent-manifest.json"
    content = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != content:
        raise ValueError(f"Existing agent manifest differs: {target}")
    target.write_text(content, encoding="utf-8")
    return manifest


def task_input(row, benchmark):
    """Allowlist agent-visible fields; reference patches, tests and answers stay out."""
    if benchmark == "swebench":
        return dict(id=row["instance_id"], benchmark=benchmark, split="test", repo=row["repo"],
                    base_commit=row["base_commit"], question=row["problem_statement"])
    return dict(id=str(row["task_id"]), benchmark=benchmark, split="test", question=row["intent"],
                sites=row["sites"], start_url=row["start_url"], require_login=row["require_login"])


def iter_cases(data_dir, benchmark):
    spec = SOURCES[benchmark]
    path = Path(data_dir) / spec["filename"]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Pinned source checksum mismatch: {path}")
    for row in _rows(path, benchmark):
        yield task_input(row, benchmark)


def get_raw(data_dir, benchmark, case_id):
    """Evaluator/environment configuration only; never serialize this into a model prompt."""
    spec = SOURCES[benchmark]
    path = Path(data_dir) / spec["filename"]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Pinned source checksum mismatch: {path}")
    for row in _rows(path, benchmark):
        key = row["instance_id"] if benchmark == "swebench" else str(row["task_id"])
        if key == str(case_id):
            return row
    raise ValueError(f"Unknown {benchmark} task: {case_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_dir, download=args.download), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
