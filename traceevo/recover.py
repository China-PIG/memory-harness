"""Offline import of sealed ALFWorld responses rejected by older parsers."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .alfworld_adapter import validate_manifest
from .audit import audit
from .baselines import ReasoningBankWriter
from .cli import git_info, load_config, lock, phase_rows, receipt_matches, require
from .core import Artifacts, MemoryStore, SystemTraceRecorder, digest, publish, read
from .memory import ExperienceExtractor
from .memory_trace import record_memory_trace
from .runner import make_policy, usage_from

SOURCE_COMMIT = "ed53f80a57c8874ac1bcdde23e5891baa5e79f83"
LEARN_COMMIT = "71f4dcb276b357d42c4d095425ccb34f93373e38"


def recover_response(folder, a, reg, policy, cfg, task, index, parent, initial, *, phase="smoke"):
    """Continue the sealed attempt after the extractor response. No model or environment is constructed."""
    key = f"{index:03d}-B"
    system, scope, writer_type, options = {
        "smoke": ("reasoningbank", "smoke", ReasoningBankWriter, dict(require_overflow=True)),
        "learn": ("traceevo", "formal", ExperienceExtractor, dict(require_alias=True)),
    }[phase]
    attempts = list((folder / phase / "attempts" / key).iterdir())
    require(len(attempts) == 1, "Need a single uncommitted attempt")
    attempt = attempts[0]
    result = read(attempt / "result.json")
    old = a.get(result["system_trace_ref"])
    binding = old["binding"]
    expected = dict(
        system=system,
        phase=phase,
        arm="B",
        task_id=task["task_id"],
        task_index=index,
        run_id=reg["run_id"],
        bank_snapshot_ref=parent,
        scope_id=cfg["scope_id"] + ":" + reg["run_id"] + ":" + scope,
        policy_bundle_ref=reg["binding"]["policy_bundle_ref"],
    )
    require(
        all(binding[k] == v for k, v in expected.items()) and all(result[k] == v for k, v in binding.items()),
        "Wrong run, task, policy or parent bank",
    )
    require(
        result["learning_status"] == "error"
        and result["learning_error"] == "ValueError"
        and result["bank_after_ref"] == parent
        and result["error_type"] is None
        and type(result["score"]) is int
        and result["score"] in (0, 1)
        and (initial is None or result["initial_ref"] == initial),
        "Not a scored extraction failure",
    )
    events = old["events"]
    require(len(events) >= 4, "Incomplete trace")
    request, response, error, terminal = events[-4:]
    require(
        error.get("stage") == "extract_or_write"
        and error["event_type"] == "stage_error"
        and terminal["event_type"] == "terminal"
        and terminal["learning_status"] == "error"
        and terminal["raw_ref"] == result["raw_ref"]
        and terminal["bank_after_ref"] == parent,
        "Not a sealed extractor failure",
    )
    require(
        request["event_type"] == "model_request"
        and response["event_type"] == "model_response"
        and request["role"] == response["role"] == "extractor"
        and request["call_id"] == response["call_id"]
        and request["request"]["model"] == response["actual_model"] == cfg["chat"]["model"]
        and response["finish_reason"] == "stop",
        "No complete matching extractor response",
    )
    raw_ref = result["raw_ref"]
    raw = a.get(raw_ref)
    require(
        raw["agent_trace_ref"] == result["agent_trace_ref"]
        and raw["initial_state_ref"] == result["initial_ref"]
        and a.get(raw["initial_state_ref"])
        == dict(observation=raw["task"]["observation"], description=raw["task"]["description"])
        and raw["task"]["task_id"] == task["task_id"]
        and raw["task"]["split"] == task["split"] == "train"
        and raw["task"]["case_fingerprint"] == task["case_fingerprint"]
        and raw["outcome"] == dict(status=result["status"], steps=result["steps"])
        and all(raw[k] == v for k, v in binding.items()),
        "Trajectory mismatch",
    )
    prompt_ref = a.get(binding["policy_bundle_ref"])["extraction_prompt_ref"]
    prompt = a.get(prompt_ref)["text"]
    writer = writer_type(a, None, prompt, prompt_ref)
    view = writer.learning_view(raw_ref, cfg["feedback_to_extractor"])
    system_msg, user_msg = request["request"]["messages"]
    require(
        system_msg == dict(role="system", content=prompt)
        and user_msg["role"] == "user"
        and json.loads(user_msg["content"]) == view,
        "Extractor input mismatch",
    )
    outputs = {e["stage"]: a.get(e["output_ref"]) for e in events if e["event_type"] == "stage"}
    store = MemoryStore(a, binding["scope_id"])
    recovered = attempt / "recovery"
    sr = SystemTraceRecorder(recovered / "system.jsonl", binding, a)
    try:
        sr.import_prefix(result["system_trace_ref"], len(events) - 2)
        items, extraction = writer.from_response(
            raw_ref,
            a.put("learning_view", view),
            a.put("extraction_response", {"text": response["content"]}),
            sr,
            **options,
        )
        sr.stage(
            "extract",
            {"raw_ref": raw_ref},
            {"extraction_ref": extraction, "items": items},
            prompt_ref,
            cost=usage_from([]),
            reused_call_id=response["call_id"],
        )
        after = store.commit(parent, items, raw_ref, extraction, binding["attempt_id"])
        sr.stage(
            "write",
            {"parent_ref": parent, "extraction_ref": extraction},
            {"after_ref": after, "experience_ids": [x["experience_id"] for x in items]},
            a.get(policy)["write_policy_ref"],
            cost=usage_from([]),
        )
        memory = record_memory_trace(
            store,
            binding,
            recovered,
            after,
            outputs["retrieve"],
            outputs["rank"],
            outputs["prepare_delivery"],
            sr.events,
            result["score"],
        )
        sr.emit(
            "terminal",
            status=result["status"],
            learning_status="written",
            bank_after_ref=after,
            agent_trace_ref=result["agent_trace_ref"],
            raw_ref=raw_ref,
            memory_trace_ref=memory,
        )
        updated = dict(
            result,
            memory_trace_ref=memory,
            system_trace_ref=sr.seal(),
            bank_after_ref=after,
            learning_error=None,
            learning_status="written",
            recovered_from=result["system_trace_ref"],
            recovery_policy_ref=policy,
        )
    finally:
        sr.close()
    publish(recovered / "result.json", updated)
    publish(folder / phase / "receipts" / (key + ".json"), updated)
    print(
        f"Recovered {key} score={result['score']} steps={result['steps']} "
        f"items={len(items)} additional_api_calls=0",
        flush=True,
    )


def import_smoke(source, destination, config):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    require(source.is_dir() and not destination.is_relative_to(source), "Choose separate run directories")
    require(
        not destination.exists(), "Destination already exists. Resume that run instead of importing again."
    )
    commit = git_info()
    cfg, texts = load_config(config)
    manifest = read(source / "task_manifest.json")
    validate_manifest(manifest)
    preflight = read(source / "adapter_preflight.json")
    require(preflight["match"] and preflight["profile"] == manifest["source_profile"], "Preflight mismatch")
    tasks = manifest["groups"]["smoke"]
    with lock(source / ".suite.lock"), tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        require(
            not any(
                (source / system / phase).exists()
                for system in ("traceevo", "reasoningbank", "expel")
                for phase in ("learn", "dev")
            )
            and not (source / "expel" / "registration.json").exists(),
            "Only a pre-learning ReasoningBank smoke interruption can be imported",
        )
        stage = Path(tmp) / "run"
        publish(stage / "task_manifest.json", manifest)
        publish(stage / "adapter_preflight.json", preflight)
        for system in ("traceevo", "reasoningbank"):
            original, folder = source / system, stage / system
            reg = read(original / "registration.json")
            binding = reg["binding"]
            require(binding["code_commit"] == SOURCE_COMMIT, "Unsupported source revision")
            for relative in ("artifacts", "smoke/receipts", "smoke/attempts"):
                if (original / relative).is_dir():
                    shutil.copytree(original / relative, folder / relative)
            a = Artifacts(folder / "artifacts")
            config_for_system = dict(cfg, system=system, approved_for_paid_run=True)
            require(
                a.get(binding["config_ref"]) == config_for_system
                and a.get(binding["manifest_ref"]) == manifest,
                "Changed configuration or task manifest",
            )
            policy = make_policy(a, config_for_system, *texts)
            rows = phase_rows(folder, "smoke")
            if system == "traceevo":
                baseline = reg
                peers = rows
                summary = read(original / "smoke" / "summary.json")
                require(
                    policy == binding["policy_bundle_ref"]
                    and summary["rows"] == peers
                    and len(peers) == len(tasks)
                    and summary["engineering_smoke_gate_passed"],
                    "Incomplete or changed TraceEvo smoke",
                )
            else:
                require(
                    binding["paired_run_id"] == baseline["run_id"]
                    and binding["environment_ref"] == baseline["binding"]["environment_ref"]
                    and len(rows) < len(tasks),
                    "Not a matched partial ReasoningBank smoke",
                )
                old_policy, active = a.get(binding["policy_bundle_ref"]), a.get(policy)
                require(
                    all(
                        old_policy[k] == v
                        for k, v in active.items()
                        if k not in ("extraction_prompt_ref", "write_policy_ref")
                    ),
                    "Non-writer policy changed",
                )
            parent = MemoryStore(a, cfg["scope_id"] + ":" + reg["run_id"] + ":smoke").empty()
            for i, row in enumerate(rows):
                require(
                    receipt_matches(reg, "smoke", row)
                    and row["task_id"] == tasks[i]["task_id"]
                    and row["initial_ref"] == peers[i]["initial_ref"]
                    and row["bank_snapshot_ref"] == parent
                    and row["task_index"] == i
                    and row["system"] == system,
                    "Broken smoke prefix",
                )
                parent = row["bank_after_ref"]
            if system == "reasoningbank":
                n = len(rows)
                recover_response(
                    folder, a, reg, policy, config_for_system, tasks[n], n, parent, peers[n]["initial_ref"]
                )
                rows = phase_rows(folder, "smoke")
            checks = audit(folder, "smoke")
            require(
                not checks["consistency_errors"] and checks["committed_receipts"] == len(rows),
                "Imported smoke did not pass audit",
            )
            provenance = dict(registration=reg, receipt_hashes={r["task_id"]: digest(r) for r in rows})
            publish(
                folder / "registration.json",
                dict(
                    run_id=reg["run_id"],
                    binding=dict(binding, code_commit=commit, policy_bundle_ref=policy),
                    imported_smoke=provenance,
                ),
            )
        stage.rename(destination)
    print("Imported smoke to", destination)


def import_learning(source, destination, config, *, quarantine_invalid=False):
    """Keep all three smoke histories and the committed TraceEvo learning prefix."""
    from .compare import SYSTEMS, aligned_rows

    source, destination = Path(source).resolve(), Path(destination).resolve()
    require(source.is_dir() and not destination.is_relative_to(source), "Choose separate run directories")
    require(not destination.exists(), "Destination exists. Resume that run instead of importing again.")
    commit = git_info()
    cfg, texts = load_config(config)
    with lock(source / ".suite.lock"), tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        manifest = read(source / "task_manifest.json")
        validate_manifest(manifest)
        preflight = read(source / "adapter_preflight.json")
        require(
            preflight["match"] and preflight["profile"] == manifest["source_profile"], "Preflight mismatch"
        )
        require(
            not any((source / s / "dev").exists() for s in SYSTEMS)
            and not any((source / s / "learn").exists() for s in SYSTEMS if s != "traceevo")
            and not (source / "traceevo/learn/summary.json").exists(),
            "Expected an interruption during TraceEvo learning",
        )
        aligned_rows(source, "smoke")
        stage = Path(tmp) / "run"
        publish(stage / "task_manifest.json", manifest)
        publish(stage / "adapter_preflight.json", preflight)
        for system in SYSTEMS:
            original, folder = source / system, stage / system
            reg = read(original / "registration.json")
            binding = reg["binding"]
            require(binding["code_commit"] == LEARN_COMMIT, "Unsupported learning run revision")
            require(
                read(original / "smoke/summary.json")["engineering_smoke_gate_passed"], "Smoke gate failed"
            )
            # Regenerate path-dependent reports in the destination; never edit the source attempts.
            shutil.copytree(original / "artifacts", folder / "artifacts")
            a = Artifacts(folder / "artifacts")
            active_cfg = dict(cfg, system=system, approved_for_paid_run=True)
            require(
                a.get(binding["config_ref"]) == active_cfg and a.get(binding["manifest_ref"]) == manifest,
                "Changed configuration or task manifest",
            )
            policy = make_policy(a, active_cfg, *texts)
            require(policy == binding["policy_bundle_ref"], "Policy changed since learning started")
            if quarantine_invalid:
                active_cfg["quarantine_invalid"] = True
            new_reg = dict(
                reg, binding=dict(binding, code_commit=commit, config_ref=a.put("config", active_cfg))
            )
            for phase in ("smoke", "learn") if system == "traceevo" else ("smoke",):
                for name in ("attempts", "receipts"):
                    src = original / phase / name
                    if src.is_dir():
                        shutil.copytree(src, folder / phase / name)
                rows = phase_rows(folder, phase)
                tasks = manifest["groups"][phase]
                if phase == "learn":
                    n = len(rows)
                    require(n < len(tasks), "Expected an uncommitted learning attempt")
                    parent = MemoryStore(a, cfg["scope_id"] + ":" + reg["run_id"] + ":formal").empty()
                    for i, row in enumerate(rows):
                        require(
                            receipt_matches(reg, phase, row)
                            and row["system"] == system
                            and row["task_id"] == tasks[i]["task_id"]
                            and row["task_index"] == i
                            and row["bank_snapshot_ref"] == parent
                            and row["arm"] == "B",
                            "Broken learning prefix",
                        )
                        parent = row["bank_after_ref"]
                    recover_response(
                        folder, a, reg, policy, active_cfg, tasks[n], n, parent, None, phase=phase
                    )
                    rows = phase_rows(folder, phase)
                checks = audit(folder, phase)
                require(
                    not checks["consistency_errors"] and checks["committed_receipts"] == len(rows),
                    f"Imported {system}/{phase} did not pass audit",
                )
                hashes = {r["task_id"]: digest(r) for r in rows}
                if phase == "learn":
                    new_reg["imported_learn"] = dict(registration=reg, receipt_hashes=hashes)
                else:
                    # Keep imported_smoke intact: some RB rows belong to the earlier v1 prompt.
                    new_reg["smoke_source"] = dict(binding=binding, receipt_hashes=hashes)
            publish(folder / "registration.json", new_reg)
        stage.rename(destination)
    print("Imported smoke and learning prefix to", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--from-learn", action="store_true")
    parser.add_argument("--quarantine-invalid", action="store_true")
    args = parser.parse_args()
    if args.from_learn:
        import_learning(args.source, args.output, args.config, quarantine_invalid=args.quarantine_invalid)
    elif args.quarantine_invalid:
        parser.error("--quarantine-invalid requires --from-learn")
    else:
        import_smoke(args.source, args.output, args.config)
