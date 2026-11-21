"""Prospective small-panel amendment, shared by runs that use the same frozen data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .benchmark_native import bind, read_json
from .records import publish_json, ref


FILE = "formal-panel-40-60.json"
DIRECTORY = "sampled-40-60"
FORMAL = {"test", "external"}
SALT = "memory-harness/2026-11-21/40+60/v1"


def priority(bench, key):
    return sha256(f"{SALT}|{bench}|{key}".encode()).hexdigest()


def _balanced(bench, pool, members, n, initial=()):
    """Fill the least represented available type, with hash-only tie breaking."""
    buckets = defaultdict(list)
    picked = list(initial)
    already = set(picked)
    for qid in pool:
        if qid not in already:
            buckets[members[qid]["category"]].append(qid)
    for bucket in buckets.values():
        bucket.sort(key=lambda q: priority(bench, q), reverse=True)
    counts = Counter(members[q]["category"] for q in picked)
    while len(picked) < n:
        available = [k for k, v in buckets.items() if v]
        if not available:
            raise ValueError("Insufficient unseen questions for this stratum")
        k = min(available, key=lambda c: (counts[c], priority(bench, buckets[c][-1])))
        picked.append(buckets[k].pop())
        counts[k] += 1
    return picked


def draw(manifest, excluded):
    members = manifest["members"]["longmemeval"]
    pool = [q for q, m in members.items() if m["split"] == "test" and q not in excluded["longmemeval"]]
    abstain = sorted((q for q in pool if "_abs" in q), key=lambda q: priority("longmemeval", q))
    if not abstain:
        raise ValueError("No unseen abstention question")
    longmem = _balanced("longmemeval", pool, members, 40, abstain[:2])
    if len({members[q]["category"] for q in longmem}) != 6:
        raise ValueError("The LongMemEval panel must cover six categories")
    members = manifest["members"]["locomo"]
    by_group = defaultdict(list)
    for q, m in members.items():
        if m["split"] == "external" and q not in excluded["locomo"]:
            by_group[m["group"]].append(q)
    if len(by_group) != 10:
        raise ValueError("The external panel must cover all ten conversations")
    locomo = [q for g in sorted(by_group) for q in _balanced("locomo", by_group[g], members, 6)]
    return {"longmemeval": longmem, "locomo": locomo}


def register_panel(root):
    manifest = read_json(root / "data/manifest.json")
    target = root / "data" / FILE
    if target.exists():
        return read_scope(root, manifest)
    excluded = {}
    for bench, split in [("longmemeval","test"), ("locomo","external")]:
        heldout = [q for q,m in manifest["members"][bench].items() if m["split"] == split]
        by_hash = {sha256(q.encode()).hexdigest()[:20]:q for q in heldout}
        seen = set()
        for run in [root, *sorted((root / "replications").glob("*"))]:
            for d in (run / "predictions" / split / bench).glob("*/*"):
                if d.is_dir():
                    seen.add(by_hash[d.name])
            for f in (run / "scores").glob(f"*/{split}/{bench}/*/*.json"):
                seen.update(r["id"] for r in read_json(f) if r["status"] != "not_run")
            for f in (run / "judge" / bench).glob("*/input.json"):
                qid = read_json(f)["id"]
                if qid in heldout:
                    seen.add(qid)
        excluded[bench] = sorted(seen)
    scope = dict(protocol=SALT, parent_ref=ref(read_json(root/"registration.json")),
                 members_ref=manifest["membership_sha256"], seeds=[42,43], excluded=excluded,
                 ids=draw(manifest,excluded),
                 system_rule="First verified, non-identity frozen B to enter the panel; one system only.",
                 sampling="Reserve two available abstention items, then balance six LongMemEval types. "
                          "Select six questions per LoCoMo conversation, balancing available types. "
                          "Ties use ascending SHA-256 of protocol|benchmark|ID. Preserve original histories.")
    bind(target, scope)
    return scope


def read_scope(root, manifest):
    target = root / "data" / FILE
    if not target.exists():
        return None
    scope = read_json(target)
    if (scope["protocol"] != SALT or scope["members_ref"] != manifest["membership_sha256"]
            or scope["seeds"] != [42,43] or draw(manifest, scope["excluded"]) != scope["ids"]):
        raise ValueError("The formal panel differs from the registered design")
    return scope


def output_root(root, split):
    return root / DIRECTORY if split in FORMAL and (root/"data"/FILE).is_file() else root


def selection(root):
    path = root/"data"/DIRECTORY/"selected-system.json"
    return read_json(path) if path.is_file() else None


def admit(root, plan, system, frozen, scope):
    """Publish exactly one eligible system before the first confirmatory prediction."""
    if not scope:
        return True
    if (frozen["plan_ref"] != ref(plan) or scope["parent_ref"] != ref(plan)
            or plan["config"]["seeds"] != scope["seeds"]):
        raise ValueError("Panel does not match the freeze or parent registration")
    if frozen["identity_control"] or frozen["selected"] == "A" or frozen["settings"] == plan["config"]["baseline"]:
        return False
    choice = dict(system=system, freeze_ref=ref(frozen), panel_ref=ref(scope))
    path = root/"data"/DIRECTORY/"selected-system.json"
    try:
        publish_json(path, choice)
    except FileExistsError:
        pass
    return read_json(path) == choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    panel = register_panel(args.root.resolve())
    print(ref(panel), {k:len(v) for k,v in panel["ids"].items()})
