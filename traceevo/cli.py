"""Sequential, task-boundary resumable experiment CLI. No Valid Unseen route."""

import argparse
import collections
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from .alfworld_adapter import (
    TYPES,
    ALFWorldAdapter,
    make_manifest,
    validate_manifest,
    verify_install,
)
from .baselines import ExpeLStore
from .core import Artifacts, MemoryStore, digest, filehash, new_id, publish, read
from .models import MaaSClient
from .runner import EpisodeRunner, make_policy

DEV_BASE = "c838294c300871250a409789ddaf976d3e5bbbec"
SLOW_TRANSPORT = dict(min_interval_s=6.0, retry_delay_s=60, max_retry_wait_s=900, max_attempts=5)


def dev_transport_revision(commit, registered):
    """Only the reviewed transport patch can continue a c838294 dev registration."""
    if commit == registered:
        return
    root = Path(__file__).resolve().parent.parent

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    require(
        registered == DEV_BASE and git("log", "-1", "--format=%P", commit) == DEV_BASE,
        "transport continuation requires the direct rate-limit patch for c838294",
    )
    paths = set(git("diff", "--name-only", DEV_BASE, commit).splitlines())
    require(
        paths
        <= {
            "traceevo/cli.py",
            "traceevo/compare.py",
            "traceevo/models.py",
            "scripts/resume_alfworld.sh",
            "tests/test_rate_limit.py",
            "docs/ALFWORLD.md",
        },
        "unexpected code changes since the registered dev run",
    )


def require(cond, message):
    if not cond:
        raise ValueError(message)


def load_config(path):
    p = Path(path)
    cfg = read(p)
    require(
        set(cfg)
        == {
            "schema_version",
            "approved_for_paid_run",
            "scope_id",
            "environment_seed",
            "selection_seed",
            "max_steps",
            "top_k",
            "memory_budget_chars",
            "feedback_to_extractor",
            "agent_prompt",
            "fewshot",
            "extraction_prompt",
            "chat",
            "embedding",
        },
        "unexpected config fields",
    )
    require(cfg["schema_version"] == "1", "schema version")
    require(type(cfg["max_steps"]) is int and cfg["max_steps"] > 0, "max_steps")
    require(type(cfg["top_k"]) is int and cfg["top_k"] > 0, "top_k")
    require(type(cfg["memory_budget_chars"]) is int and cfg["memory_budget_chars"] >= 0, "budget")
    require(type(cfg["feedback_to_extractor"]) is bool, "feedback config")
    require(cfg["chat"]["seed_supported"] is False, "MaaS V2 seed not sent")
    require(cfg["chat"]["thinking"] in ("enabled", "disabled"), "thinking")
    require(cfg["chat"]["model"].lower().startswith("deepseek"), "DeepSeek required")
    require(
        type(cfg["chat"]["max_completion_tokens"]) is int and cfg["chat"]["max_completion_tokens"] > 0,
        "max_completion_tokens",
    )
    require(
        type(cfg["embedding"]["dimensions"]) is int and cfg["embedding"]["dimensions"] > 0,
        "embedding dimensions",
    )
    for key in ("chat", "embedding"):
        c = cfg[key]
        require(c["api_key_env"].isidentifier(), "specify the name of a key environment variable")
        require(type(c["max_attempts"]) is int and 1 <= c["max_attempts"] <= 5, "retry attempts")
        for name in ("timeout_s", "min_interval_s", "retry_delay_s", "max_retry_wait_s"):
            require(type(c[name]) in (int, float) and c[name] > 0, "invalid request timing")
        require(
            set(c)
            <= (
                {
                    "model",
                    "endpoint",
                    "region",
                    "api_key_env",
                    "timeout_s",
                    "max_attempts",
                    "min_interval_s",
                    "retry_delay_s",
                    "max_retry_wait_s",
                }
                | (
                    {"temperature", "max_completion_tokens", "thinking", "seed_supported"}
                    if key == "chat"
                    else {"dimensions"}
                )
            ),
            "unknown model config field",
        )
    texts = [
        (p.parent / cfg[k]).read_text(encoding="utf-8")
        for k in ("agent_prompt", "fewshot", "extraction_prompt")
    ]
    require(all(x.strip() for x in texts), "empty prompts")
    return cfg, texts


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            return
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def git_info():
    root = Path(__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    require(not dirty, "tracked project files changed; commit before running")
    return commit


def environment_profile(source):
    p = verify_install(source)
    return dict(
        alfworld=p,
        python=sys.version,
        platform=platform.platform(),
        packages=[
            list(x)
            for x in sorted(
                {
                    (d.metadata["Name"], d.version)
                    for d in importlib.metadata.distributions()
                    if d.metadata["Name"]
                }
            )
        ],
    )


def phase_rows(root, phase):
    return [read(p) for p in sorted((root / phase / "receipts").glob("*.json"))]


def receipt_matches(reg, phase, row):
    if row["run_id"] != reg["run_id"] or row["phase"] != phase:
        return False
    if phase == "smoke" and "smoke_source" in reg:
        if reg["smoke_source"]["receipt_hashes"].get(row["task_id"]) != digest(row):
            return False
    if phase in ("smoke", "learn") and f"imported_{phase}" in reg:
        imported = reg[f"imported_{phase}"]
        if row["task_id"] in imported["receipt_hashes"]:
            return (
                digest(row) == imported["receipt_hashes"][row["task_id"]]
                and row["policy_bundle_ref"] == imported["registration"]["binding"]["policy_bundle_ref"]
            )
    return row["policy_bundle_ref"] == reg["binding"]["policy_bundle_ref"]


def summarize(rows, planned):
    outcomes = [r["score"] for r in rows if r["score"] is not None]
    out = dict(
        planned=planned,
        finished=len(rows),
        scored=len(outcomes),
        successes=sum(outcomes),
        success_rate_scored=sum(outcomes) / len(outcomes) if outcomes else None,
        success_rate_planned=sum(outcomes) / planned if planned else None,
        unknown=len(rows) - len(outcomes),
        status_counts=dict(collections.Counter(r["status"] for r in rows)),
        mean_steps=sum(r["steps"] for r in rows) / len(rows) if rows else None,
        delivered_tasks=sum(bool(r["D"]) for r in rows),
        learning_counts=dict(collections.Counter(r["learning_status"] for r in rows)),
        per_type={},
    )
    for t in TYPES:
        rs = [r for r in rows if r["task_type"] == t]
        sc = [r["score"] for r in rs if r["score"] is not None]
        out["per_type"][t] = dict(
            finished=len(rs),
            scored=len(sc),
            successes=sum(sc),
            success_rate=sum(sc) / len(sc) if sc else None,
        )
    for role in ("agent_cost", "system_cost"):
        out[role] = {}
        for k in (
            "attempts",
            "logical_calls",
            "retry_attempts",
            "response_count",
            "error_count",
            "unaccounted_attempts",
            "prompt_tokens_known_sum",
            "completion_tokens_known_sum",
            "total_tokens_known_sum",
            "reasoning_tokens_known_sum",
        ):
            out[role][k] = sum(r[role][k] for r in rows)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
            vals = [r[role][k] for r in rows]
            out[role][k] = sum(vals) if all(v is not None for v in vals) else None
    return out


def run_phase(args, *, system="traceevo", reference=None, allow_paid=False):
    root = Path(args.run_dir).resolve()
    phase = args.phase
    slow = getattr(args, "slow_maas", False)
    if slow:
        require(
            phase == "dev" and (root / "registration.json").is_file(),
            "slow continuation is only for registered dev runs",
        )
    manifest = read(args.manifest)
    validate_manifest(manifest)
    cfg, texts = load_config(args.config)
    require(
        allow_paid or cfg["approved_for_paid_run"] is True,
        "review config, then explicitly approve paid execution",
    )
    cfg["system"] = system
    cfg["approved_for_paid_run"] = True
    if getattr(args, "quarantine_invalid", False):
        cfg["quarantine_invalid"] = True
    if system == "expel":
        require(cfg["feedback_to_extractor"], "ExpeL requires train feedback")
    require(
        all(
            cfg[k]["region"] != "CONFIRM_ON_SERVER" and cfg[k]["region"].strip()
            for k in ("chat", "embedding")
        ),
        "confirm MaaS regions",
    )
    require(cfg["selection_seed"] == manifest["selection_seed"], "selection seed mismatch")
    source = Path(args.alfworld_source).resolve()
    envprofile = environment_profile(source)
    require(envprofile["alfworld"] == manifest["source_profile"], "ALFWorld dependency profile changed")
    # No real calls before verifying all selected files for this phase.
    data = Path(args.data).resolve()
    for row in manifest["groups"][phase]:
        p = (data / row["game_rel"]).resolve()
        require(
            p.is_relative_to(data / "json_2.1.1" / row["split"])
            and filehash(p) == row["game_sha256"]
            and filehash(p.parent / "traj_data.json") == row["metadata_sha256"],
            "selected data changed",
        )
    with lock(root / ".run.lock"):
        a = Artifacts(root / "artifacts")
        policy = make_policy(a, cfg, *texts)
        binding = dict(
            manifest_ref=a.put("manifest", manifest),
            policy_bundle_ref=policy,
            config_ref=a.put("config", cfg),
            environment_ref=a.put("environment_profile", envprofile),
            code_commit=git_info(),
        )
        registration = root / "registration.json"
        executing_commit = binding["code_commit"]
        if slow:
            original = read(registration)["binding"]
            dev_transport_revision(executing_commit, original["code_commit"])
            # The registered experiment is immutable. Record the transport revision separately.
            binding["code_commit"] = original["code_commit"]
        if reference is not None:
            other = read(reference / "registration.json")["binding"]
            common = Artifacts(reference / "artifacts").get(other["config_ref"])
            require(dict(common, system=system) == cfg, "shared comparison config mismatch")
            for key in ("manifest_ref", "environment_ref", "code_commit"):
                require(binding[key] == other[key], "shared comparison input mismatch: " + key)
            baseline = Artifacts(reference / "artifacts").get(other["policy_bundle_ref"])
            active = a.get(policy)
            for key in (
                "agent_prompt_ref",
                "fewshot_ref",
                "model_profile_ref",
                "execution_policy_ref",
                "embedding_profile_ref",
            ):
                require(active[key] == baseline[key], "shared comparison policy mismatch: " + key)
            binding["paired_run_id"] = read(reference / "registration.json")["run_id"]
        if registration.exists():
            reg = read(registration)
            require(reg["binding"] == binding, "run inputs changed; use new run ID")
        else:
            require(phase == "smoke", "start with smoke")
            reg = dict(run_id=new_id(), binding=binding)
            publish(registration, reg)
        run_id = reg["run_id"]
        scope = cfg["scope_id"] + (":" + run_id + ":smoke" if phase == "smoke" else ":" + run_id + ":formal")
        store = (ExpeLStore if system == "expel" else MemoryStore)(a, scope)
        empty = store.empty()
        if phase != "smoke":
            smoke = read(root / "smoke" / "summary.json")
            require(smoke["engineering_smoke_gate_passed"], "smoke engineering gate not passed")
        if phase == "dev":
            learn = read(root / "learn" / "summary.json")
            require(learn["phase_complete"], "learning incomplete")
            frozen = learn["final_bank_ref"]
            store.open(frozen)
            require(learn["policy_bundle_ref"] == policy, "policy mismatch")
        else:
            frozen = None
        if (root / phase / "summary.json").exists():
            if not all((root / phase / name).exists() for name in ("per_task.csv", "memory_history.csv")):
                export(root, phase)
            print("Already complete:", root / phase / "summary.json")
            return
        # shared clients: same DeepSeek profile across roles and arms
        profiles = {k: dict(cfg[k]) for k in ("chat", "embedding")}
        transport = root / phase / "transport.json"
        if slow:
            for profile in profiles.values():
                for key, value in SLOW_TRANSPORT.items():
                    profile[key] = max(profile[key], value)
            metadata = dict(
                registered_commit=binding["code_commit"],
                executing_commit=executing_commit,
                run_id=run_id,
                profiles=profiles,
                policy_bundle_ref=policy,
            )
            publish(transport, metadata)
            transport_ref = a.put("transport", metadata)
            print("Slow MaaS retry policy:", transport, flush=True)
        elif transport.exists():
            raise ValueError("Resume this dev run with --slow-maas")
        model = MaaSClient(profiles["chat"])
        embedder = MaaSClient(profiles["embedding"])
        runner = EpisodeRunner(a, store, model, embedder, cfg, policy)
        current = empty
        rows = []
        planned = manifest["groups"][phase]
        arms = ("A", "B") if phase == "dev" and reference is None else ("B",)
        for i, row0 in enumerate(planned):
            row = dict(row0, dataset_revision=manifest["dataset_revision"])
            paired_initial = None
            if reference is not None:
                peer = read(reference / phase / "receipts" / f"{i:03d}-B.json")
                require(peer["task_id"] == row["task_id"], "comparison task mismatch")
                paired_initial = peer["initial_ref"]
            for arm in arms:
                before = (empty if arm == "A" else frozen) if phase == "dev" else current
                key = f"{i:03d}-{arm}"
                path = root / phase / "receipts" / (key + ".json")
                attempts = root / phase / "attempts" / key
                task_index = i + (len(manifest["groups"]["learn"]) if phase == "dev" else 0)
                if path.exists():
                    r = read(path)
                    require(
                        r["task_id"] == row["task_id"]
                        and r["bank_snapshot_ref"] == before
                        and receipt_matches(reg, phase, r),
                        "receipt binding mismatch",
                    )
                    progress = "REUSED "
                else:
                    if attempts.exists() and any(attempts.iterdir()) and not args.retry_interrupted:
                        raise RuntimeError(
                            f"Uncommitted attempt at {attempts}; inspect then rerun with --retry-interrupted (extra API cost)"
                        )
                    attempt = attempts / new_id()
                    env = ALFWorldAdapter(data, row, cfg["max_steps"], cfg["environment_seed"])
                    r = runner.run(
                        env,
                        row,
                        task_index,
                        before,
                        phase=phase,
                        arm=arm,
                        run_id=run_id,
                        attempt_dir=attempt,
                        expected_initial_ref=paired_initial if arm == "B" else None,
                    )
                    if slow:
                        r["transport_ref"] = transport_ref
                    publish(attempt / "result.json", r)
                    # Do not convert API/environment errors into success/failure or silently retry a whole task.
                    if r["score"] is None or r["learning_status"] == "error":
                        print(
                            "BLOCKED",
                            key,
                            r["status"],
                            r["error_type"],
                            r["learning_error"],
                            attempt,
                            flush=True,
                        )
                        raise RuntimeError(
                            "attempt failed; no receipt or bank-head advance; inspect logs before explicit retry"
                        )
                    publish(path, r)
                    progress = ""
                rows.append(r)
                if r["learning_status"] == "quarantined":
                    print(
                        "QUARANTINED", system, phase, key, r["learning_error"], "bank unchanged", flush=True
                    )
                if paired_initial is not None:
                    require(paired_initial == r["initial_ref"], "paired initial mismatch")
                if phase == "dev":
                    require(
                        r["bank_after_ref"] == before and r["learning_status"] == "not_requested",
                        "evaluation mutated bank",
                    )
                    if arm == "A":
                        paired_initial = r["initial_ref"]
                    else:
                        require(r["initial_ref"] == paired_initial, "paired initial mismatch")
                else:
                    current = r["bank_after_ref"]
                print(
                    f"{progress}{phase} {i + 1}/{len(planned)} {arm} score={r['score']} steps={r['steps']} D={len(r['D'])} bank={r['bank_after_ref'][:17]}",
                    flush=True,
                )
        summary = dict(
            system=system,
            phase=phase,
            phase_complete=True,
            policy_bundle_ref=policy,
            final_bank_ref=frozen if phase == "dev" else current,
            manifest_ref=binding["manifest_ref"],
            rows=rows,
            aggregate={arm: summarize([r for r in rows if r["arm"] == arm], len(planned)) for arm in arms},
        )
        if f"imported_{phase}" in reg:
            summary[f"imported_{phase}"] = reg[f"imported_{phase}"]
        if phase == "smoke":
            summary["engineering_smoke_gate_passed"] = bool(
                len(rows) == 12
                and any(r["learning_status"] == "written" for r in rows)
                and any(r["D"] for r in rows)
                and all(r["score"] is not None for r in rows)
            )
        if "A" in arms:
            pairs = list(zip(rows[::2], rows[1::2]))
            summary["paired"] = paired(pairs)
        publish(root / phase / "summary.json", summary)
        print("SAVED", root / phase / "summary.json", flush=True)
        export(root, phase)


def paired(pairs):
    return dict(
        B_only_success=sum(b["score"] == 1 and a["score"] == 0 for a, b in pairs),
        A_only_success=sum(a["score"] == 1 and b["score"] == 0 for a, b in pairs),
        both_success=sum(a["score"] == b["score"] == 1 for a, b in pairs),
        both_failure=sum(a["score"] == b["score"] == 0 for a, b in pairs),
        delta_success_rate=sum(b["score"] - a["score"] for a, b in pairs) / len(pairs),
    )


def export(root, phase):
    root = Path(root)
    summary = read(root / phase / "summary.json")
    rows = summary["rows"]
    csvpath = root / phase / "per_task.csv"
    fields = [
        "task_id",
        "task_type",
        "system",
        "arm",
        "status",
        "score",
        "steps",
        "learning_status",
        "learning_error",
        "B",
        "C",
        "R",
        "D",
        "initial_ref",
        "raw_ref",
        "agent_trace_ref",
        "memory_trace_ref",
        "system_trace_ref",
        "bank_snapshot_ref",
        "bank_after_ref",
        "agent_cost",
        "system_cost",
    ]
    with csvpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: json.dumps(r.get(k), ensure_ascii=False)
                    if isinstance(r.get(k), (list, dict))
                    else r.get(k)
                    for k in fields
                }
            )
    a = Artifacts(root / "artifacts")
    with (root / phase / "memory_history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "task_index",
                "task_id",
                "task_score",
                "experience_id",
                "change",
                "before_ref",
                "after_ref",
                "eligible",
                "score_type",
                "retrieval_score",
                "selected_rank",
                "delivery_count",
                "memory_trace_ref",
                "system_trace_ref",
            ]
        )
        for r in rows:
            for x in a.get(r["memory_trace_ref"])["events"][0]["items"]:
                w.writerow(
                    [
                        r["task_index"],
                        r["task_id"],
                        r["score"],
                        x["experience_id"],
                        x["change"],
                        x["before_ref"],
                        x["after_ref"],
                        x["eligible"],
                        x["score_type"],
                        x["score"],
                        x["selected_rank"],
                        len(x["confirmed_call_ids"]),
                        r["memory_trace_ref"],
                        r["system_trace_ref"],
                    ]
                )
    print("Exported", csvpath)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--data", required=True)
    m.add_argument("--alfworld-source", required=True)
    m.add_argument("--output", required=True)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--eval-set", choices=["sample", "full"], default="sample")
    r = sub.add_parser("run")
    r.add_argument("--phase", choices=["smoke", "learn", "dev"], required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--alfworld-source", required=True)
    r.add_argument("--manifest", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--retry-interrupted", action="store_true")
    e = sub.add_parser("report")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--phase", choices=["smoke", "learn", "dev"], required=True)
    args = p.parse_args(argv)
    if args.cmd == "manifest":
        m = make_manifest(
            Path(args.data).resolve(), args.alfworld_source, args.output, args.seed, args.eval_set
        )
        print(
            json.dumps(
                {
                    "counts": m["counts"],
                    "groups": {k: len(v) for k, v in m["groups"].items()},
                    "dataset_revision": m["dataset_revision"],
                },
                indent=2,
            )
        )
    elif args.cmd == "run":
        run_phase(args)
    else:
        export(args.run_dir, args.phase)


if __name__ == "__main__":
    main()
