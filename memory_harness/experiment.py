"""Run a controlled dataset case against NOOP with the LangGraph SQLite store."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from .adapters import LangGraphSQLiteAdapter
from .core import Attribute, Control, Kind, Operation, Scope, Status


CASE_KINDS = {"ADD": Kind.ADD, "REWRITE": Kind.UPDATE, "DELETE": Kind.DELETE}
BACKENDS = ("langgraph-sqlite",)


def _identity(value):
    return value


def _records(state, decode=_identity):
    if state.R:
        raise ValueError("Experiment backends do not project semantic relations")
    records = {unit.id: decode(unit.fields[Attribute.CONTENT]) for unit in state.U}
    if not all(isinstance(value, str) for value in records.values()):
        raise ValueError("The controlled runner expects text Memory records")
    return records


class CaptureClient:
    def __init__(self, client):
        self.client = client
        self.model_inputs = []

    @property
    def first_input(self):
        return self.model_inputs[0]["messages"] if self.model_inputs else None

    def complete(self, messages, tools, trial_id):
        self.model_inputs.append({"messages":deepcopy(messages),"tools":deepcopy(tools),"trial_id":trial_id})
        return self.client.complete(messages, tools, trial_id)


def _delivered_records(messages):
    """Locate the runner's terminal structured memory object in the actual request."""
    decoder = json.JSONDecoder()
    for message in reversed(messages or ()):
        if message.get("role") != "user" or not isinstance(message.get("content"), str):
            continue
        content = message["content"]
        for start, char in enumerate(content):
            if char != "{":
                continue
            try:
                obj, end = decoder.raw_decode(content, start)
            except ValueError:
                continue
            if (not content[end:].strip() and isinstance(obj,dict)
                    and obj.keys()=={"records","relations"}):
                return content[start:end]
        break
    return None


def run_with_memory(task, state, *, condition, client, config, root, decode=_identity):
    """Use the existing simulator, prompt builder, Agent loop and checker."""
    from agent_memory_trajectory.controlled_dataset.runner import run_trial
    from agent_memory_trajectory.controlled_dataset.runtime import replay_valid

    if task["initial_memory_relations"]:
        raise ValueError("This experiment only projects tasks without semantic relations")
    task = deepcopy(task)
    records = _records(state, decode)
    task["initial_memory_records"] = records
    capture = CaptureClient(client)
    row = run_trial(task, None, 0, capture, config, root)

    # Inspect the first messages actually passed to the model transport, not the
    # database contents or a prompt reconstructed after the run.
    visible = _delivered_records(capture.first_input)
    exposed = visible is not None and json.loads(visible) == {"records": records, "relations": {}}
    events = [{k: event[k] for k in ("name", "arguments", "response")} for event in row["tool_calls"]]
    # State-only checkers do not put a trace validity field in the trial row.
    trace_valid = (row["trace_valid"] if "trace_valid" in row else
                   replay_valid(task, row["tool_calls"], row["final_state"]))
    return {
        "condition": condition, "run_id": row["trial_id"], "status": row["status"],
        "agent_visible_memory": visible, "memory_exposed": exposed, "model_inputs": capture.model_inputs,
        "model_calls": row["model_calls"], "tool_events": events, "errors": row["errors"],
        "final_answer": row["final_messages"][-1].get("content") if row["status"] == "completed" else None,
        "task_outcome": row["task_outcome"], "gt_pass": row["parent_definition_gt_pass"],
        "trace_valid": trace_valid,
    }


def _case_kind(task, variant):
    if variant["task_id"] != task["task_id"]:
        raise ValueError("The selected case does not belong to the selected task")
    if task["initial_memory_relations"] or variant.get("relation") is not None:
        raise ValueError("These Memory backends do not support cases with semantic relations")
    if variant["gt_invariant"] is not True:
        raise ValueError("The controlled runner requires a GT-invariant case")
    kind = CASE_KINDS.get(variant["operation"])
    if kind is None:
        raise ValueError(f"Unsupported experiment operation: {variant['operation']}")
    if not all(isinstance(value, str) for value in task["initial_memory_records"].values()) or (
        kind != Kind.DELETE and not isinstance(variant.get("content"), str)
    ):
        raise ValueError("The controlled runner expects text Memory records")
    return kind


def compare(task, variant, *, backend, client_factory, config, root):
    """Seed a fresh store, then execute both arms using its verified readbacks."""
    if backend not in BACKENDS:
        raise ValueError(f"Unsupported Memory backend: {backend}")
    from agent_memory_trajectory.controlled_dataset.runtime import memory_for

    kind = _case_kind(task, variant)
    case = variant["case_id"]
    key = variant["target"]
    adapter = LangGraphSQLiteAdapter(root / "memory.sqlite", ("harness", task["task_id"]))
    capability = {(cap.kind, cap.scope) for cap in adapter.capabilities()}
    if not {(Kind.ADD, Scope.UNIT), (kind, Scope.UNIT)} <= capability:
        raise ValueError(f"{backend} cannot seed or execute {kind} on Memory units")
    expected_base = memory_for(task)["records"]
    expected_modified = memory_for(task, variant)["records"]
    if adapter.read_state().U:
        raise ValueError("Experiments require a fresh Memory store")
    for unit_id, content in expected_base.items():
        result = adapter.apply_operation(Operation(Kind.ADD, Scope.UNIT, (unit_id,), {Attribute.CONTENT: content}))
        if result.status != Status.APPLIED:
            raise RuntimeError(f"Could not seed Memory unit {unit_id}: {result.detail}")

    baseline = adapter.read_state()
    values = {} if kind == Kind.DELETE else {Attribute.CONTENT: variant["content"]}
    operation = Operation(kind, Scope.UNIT, (key,), values)
    change = adapter.apply_operation(operation)
    if change.status != Status.APPLIED or change.before != baseline:
        raise RuntimeError(f"Could not apply {case} to the baseline: {change.detail}")
    if (_records(change.before) != expected_base or _records(change.after) != expected_modified
        or expected_base == expected_modified):
        raise RuntimeError(f"{case} did not produce the expected visible Memory change")

    (root / "traces").mkdir(exist_ok=True)
    control = run_with_memory(task, change.before, condition=Control.NOOP, client=client_factory(),
                              config=config, root=root)
    modified = run_with_memory(task, change.after, condition=case, client=client_factory(),
                               config=config, root=root)
    comparable = all(r["status"] == "completed" and r["model_calls"] > 0 and r["tool_events"]
                     and r["memory_exposed"] and r["trace_valid"] for r in (control, modified))
    return {
        "task_id": task["task_id"], "case_id": case, "target": key, "backend": backend,
        "labels": change.labels.to_dict(), "semantic_evidence": None, "Task Relevance": "Undetermined",
        "before": change.before.to_dict(), "after": change.after.to_dict(),
        "control": control, "modified": modified, "comparable": comparable,
        "GT Change": False, "gt_basis": "两组沿用同一冻结任务、初始环境和 GT checker。",
        "Result Change": control["task_outcome"] != modified["task_outcome"] if comparable else None,
        "Trajectory Change": (control["tool_events"], control["model_calls"]) !=
                             (modified["tool_events"], modified["model_calls"]) if comparable else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--task", required=True, help="Task ID in the structured v2 dataset")
    parser.add_argument("--case", required=True, help="Modification case ID for the selected task")
    parser.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1"} or not url.port
        or url.username is not None or url.password is not None or url.query or url.fragment):
        parser.error("Use a loopback HTTP model server with an explicit port")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    from agent_memory_trajectory.controlled_dataset.data import load_tasks
    from agent_memory_trajectory.controlled_tasks.runner import ChatClient, NoRedirect

    task = next((task for task in load_tasks() if task["task_id"] == args.task), None)
    if task is None:
        parser.error(f"Unknown task: {args.task}")
    variant = next((variant for variant in task["variants"] if variant["case_id"] == args.case), None)
    if variant is None:
        parser.error(f"Unknown case for {args.task}: {args.case}")
    os.environ.update(OPENAI_BASE_URL=args.base_url, OPENAI_API_KEY="harness-local-no-api-key", AGENT_MODEL=args.model)
    config = {"max_tool_calls": 12, "max_requests": 13, "max_seconds": 240, "timeout": 60,
              "max_tokens": 512, "temperature": 0, "omit_seed": False, "seed": 17}
    with TemporaryDirectory(prefix="memory-harness-") as tmp:
        root = Path(tmp)

        def client_factory():
            client = ChatClient(config, root)
            client.opener = build_opener(ProxyHandler({}), NoRedirect())
            return client

        try:
            record = compare(task, variant, backend=args.backend, client_factory=client_factory, config=config, root=root)
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    record.update(model=args.model, config=config)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.task}/{args.case} ({args.backend}): {record['control']['status']} / {record['modified']['status']}; "
          f"comparable={record['comparable']}; {args.output}")
    return 0 if record["comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
