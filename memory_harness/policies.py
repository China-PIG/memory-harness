"""Render only pre-decision evidence. Parse first, then compile on an isolated copy."""

from copy import deepcopy
from dataclasses import replace
import json

from .core import Operation
from .prompts import DEFAULT_POLICY
from .records import canonical, ref
from .view import UnchangedOperation


def render_section(section, variables):
    from string import Template

    return Template(section).substitute(
        {key: canonical(value) for key, value in variables.items()}
    )


class AgentProposalPolicy:
    def __init__(self, model, artifact=None):
        self.model = model
        self.artifact = deepcopy(DEFAULT_POLICY if artifact is None else artifact)

    def decide(self, snapshot):
        p = self.artifact
        variables = dict(
            query=snapshot.retrieval.query,
            delivered=snapshot.memory,
            original_hits=snapshot.retrieval.hits,
            budget=snapshot.original_observation.prepared.policy,
        )
        messages = [
            dict(
                role="system",
                content="\n".join(
                    render_section(section, variables)
                    for section in p["sections"].values()
                )
                + "\n"
                + canonical(
                    {k: p[k] for k in ("rules", "examples", "hypotheses", "parameters")}
                ),
            ),
            dict(role="user", content=canonical(variables)),
        ]
        return self.model.complete(messages)


class RuleProposalPolicy:
    def __init__(self, decide, artifact):
        self.callback, self.artifact = decide, deepcopy(artifact)

    def decide(self, snapshot):
        return canonical(self.callback(deepcopy(snapshot)))


def parse(raw, *, require_rationale=False):
    data = raw
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith("```json") and raw.endswith("```"):
            raw = raw[7:-3]
        data = json.loads(raw)
    if not isinstance(data, dict) or data.get("decision") not in ("NOOP", "operate"):
        raise ValueError("Expected NOOP or operate")
    if require_rationale or "rationale" in data:
        if not isinstance(data.get("rationale"), str) or not data["rationale"].strip():
            raise ValueError("Decision requires a nonempty evidence rationale")
    preserve = data.get("must_preserve")
    if not isinstance(preserve, list) or not all(
        isinstance(s, str) and s for s in preserve
    ):
        raise ValueError("Invalid must_preserve")
    p = data.get("proposal")
    if data["decision"] == "NOOP":
        if p is not None:
            raise ValueError("NOOP contains a proposal")
    elif not isinstance(p, dict) or p.get("kind") not in (
        "memory_operations",
        "context_policy_change",
    ):
        raise ValueError("Missing proposal type")
    elif p["kind"] == "memory_operations" and (
        not isinstance(p.get("operations"), list)
        or not p["operations"]
        or any(
            not isinstance(o, dict)
            or not {"kind", "scope", "targets", "values"} <= o.keys()
            for o in p["operations"]
        )
    ):
        raise ValueError("Invalid operation schema")
    return data


def compile_plan(decision, snapshot, contexts, editor):
    original = snapshot.original_observation.prepared
    policy = original.policy
    state = deepcopy(snapshot.memory)
    receipts = []
    p = decision.get("proposal")
    if p and p["kind"] == "memory_operations":
        for item in p["operations"]:
            op = Operation(**item)
            state, receipt = editor.apply(state, op)
            receipts.append(receipt)
        if state == snapshot.memory:
            raise UnchangedOperation("The operation sequence cancels its own delta")
    elif p:
        changes = {k: v for k, v in p.items() if k in ("memory_chars", "version")}
        if not changes or set(p) - {"kind", *changes}:
            raise ValueError("Specify a delivery strategy version or memory_chars")
        policy = replace(policy, **changes)
        if policy == original.policy:
            raise UnchangedOperation("Requested delivery policy already active")
    prepared = contexts.prepare(state, snapshot.context_seed, policy)

    def evidence(prep):
        return [
            prep.payload["messages"][s["message_index"]]["content"][
                s["start"] : s["end"]
            ]
            for s in prep.spans
        ]

    for text in decision["must_preserve"]:
        if not all(
            any(text in entry for entry in evidence(c)) for c in (original, prepared)
        ):
            raise ValueError("Required evidence missing from delivery")
    return prepared, receipts


class StageProposalPolicy:
    """Select declared patches from diagnosed stages, retaining the basis for replay."""

    def __init__(self, rules):
        self.rules = deepcopy(rules)

    def propose(self, diagnosis):
        from .stage_replay import StagePatch

        proposals = []
        for rule in self.rules:
            stage = rule["stage"]
            if rule.get("parameters"):
                raise ValueError(
                    "These stage strategy versions do not accept parameters"
                )
            if "expected_change" in rule and type(rule["expected_change"]) is not bool:
                raise ValueError("Stage change expectation must be boolean")
            goal = rule.get(
                "goal", "repair" if rule.get("expected_change", True) else "reproduce"
            )
            if goal not in ("repair", "reproduce"):
                raise ValueError("Stage rule goal must be repair or reproduce")
            expected = rule.get("expected_change", goal != "reproduce")
            if goal == "reproduce" and expected:
                raise ValueError("Reproduction requires unchanged stage output")
            for finding in diagnosis:
                item = next((s for s in finding["stages"] if s["stage"] == stage), None)
                observed = {s["stage"]: s["observed"] for s in finding["stages"]}
                if (
                    item
                    and item.get("source_ref") is not None
                    and (
                        "dropped_stage" not in rule
                        or finding.get("dropped_stage") == rule["dropped_stage"]
                    )
                    and item["observed"] is rule["observed"]
                    and finding["context"]["status"] == rule["context_status"]
                    and all(
                        key in observed and observed[key] is state
                        for key, state in rule.get("when_stages", {}).items()
                    )
                ):
                    proposals.append(
                        dict(
                            patch=StagePatch(rule.get("patch_stage", stage), rule["strategy"]),
                            rule_ref=ref(rule),
                            goal=goal,
                            parameters={},
                            expected_change=expected,
                            basis=rule.get(
                                "basis", "Matched stage observation and delivery check"
                            ),
                            evidence_ref=item["source_ref"],
                            expectation=finding["expectation"],
                        )
                    )
        return proposals
