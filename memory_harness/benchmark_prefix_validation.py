"""Register the native prefix candidate and its paired BGE transport correction."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from memory_system import bounded_reasoningbank as runtime
from memory_system.prefix_passages import VERSION
from .benchmark_experiment import DEFAULT_ROOT, add_candidate, member_ids, registration
from .benchmark_formal_panel import read_scope
from .benchmark_native import bind, read_json
from .records import ref


def prepare_tokenizer():
    path = Path.home() / ".cache/memory-harness/bge-m3" / runtime.REVISION / "tokenizer.json"
    if not path.exists():
        url = f"https://huggingface.co/BAAI/bge-m3/resolve/{runtime.REVISION}/tokenizer.json"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != runtime.TOKENIZER_SHA:
            raise ValueError("Downloaded tokenizer differs from the pinned author release")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
            temporary = Path(tmp.name)
        temporary.replace(path)
    runtime.tokenizer()


def prepare(primary, out):
    original, members = registration(primary)
    cfg = original["config"]
    result = primary / "replications/bge-paced-development/candidate-dev/reasoningbank" / VERSION / "results.json"
    development = read_json(result)
    evidence = {(x["id"], x["seed"]) for x in development["rows"] if x["status"] == "complete"}
    if evidence != {(qid, seed) for qid in ("099778bb", "6aeb4375_abs") for seed in cfg["seeds"]}:
        raise ValueError("The native version needs its registered paired development evidence")
    ids = member_ids(original, members, "longmemeval", "validation")
    scope = read_scope(primary, members)
    if len(ids) != 12 or set(ids).intersection(original["development_ids"]) or not scope:
        raise ValueError("Expected the original 12 validation questions and the small held-out panel")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("data", "upstream"):
        path = out / name
        if not path.exists():
            path.symlink_to(primary / name, target_is_directory=True)
        if path.resolve() != (primary / name).resolve():
            raise ValueError(f"{name} differs from the parent experiment")
    bind(out / "registration.json", original)
    settings = {"A": cfg["baseline"], "B": dict(cfg["baseline"], rank=VERSION)}
    plan = dict(parent=ref(original), stage="validation", panel_ref=ref(scope), system="reasoningbank",
                ids=ids, seeds=cfg["seeds"], settings=settings,
                versions={k: runtime.version_for("reasoningbank", cfg, v) for k, v in settings.items()},
                schedule="All original validation questions and seeds. Fresh native write, recall and task call per arm.",
                infrastructure="Apply the 8192-token author BGE limit on embedding input only in both arms. Keep the complete stored history. Ordinary delivery for A, first original prefix plus relevant passages in B.",
                prior_evidence="Another candidate was previously evaluated on this validation panel. This candidate was developed on two development questions. Use the pre-sampled unseen tests for generalization.",
                selection=cfg["selection"], errors=cfg["retry"], scoring=cfg["validation_judge"],
                development_evidence=str(result.relative_to(primary)), evidence_ref=ref(development))
    bind(out / "bounded-reasoningbank.json", plan)
    proof = out / "predictions/dev/longmemeval/reasoningbank/prefix-development-evidence.json"
    bind(proof, dict(split="dev", id="099778bb", parent=ref(original),
                     source=str(result.relative_to(primary)), results_ref=ref(development), rows=development["rows"]))
    patch = out / "prefix-settings.json"
    bind(patch, dict(rank=VERSION))
    basis = "Original top session prefix retained, with query-relevant passages in the other four slots. Both development seeds restored 20/100 and preserved abstention on the prior regression."
    sealed = out / "validation/reasoningbank/candidate-set.json"
    if sealed.exists():
        name, = read_json(sealed)
        item = read_json(out / "candidates/reasoningbank" / (name + ".json"))
        if ref(item) != name or item["evidence_ref"] != ref(read_json(proof)) or item["version"] != plan["versions"]["B"]:
            raise ValueError("The sealed candidate differs from the prepared development version")
    else:
        name = add_candidate(out, "reasoningbank", patch, proof, basis)
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    primary = args.root.resolve()
    prepare_tokenizer()
    print(prepare(primary, primary / "replications/small-prefix-validation"))
