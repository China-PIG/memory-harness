"""Deterministic tool fixture for exercising the complete maintenance lifecycle.

This is an integration fixture, not evidence of model effectiveness.
"""

import json
from dataclasses import replace

from .agents import ModelConfig
from .maintenance_memory import from_bank
from .records import ContextSeed, TaskCriteria
from .trajectory_quality import DIMENSIONS


class DeliverySession:
    def __init__(self, gate):
        self.gate = gate
        self.state = dict(assigned=None, looked_up=False)

    def execute(self, name, arguments):
        if name == "lookup_delivery":
            self.state["looked_up"] = True
            return dict(gate=self.gate)
        if name == "assign_gate":
            self.state["assigned"] = arguments["gate"]
            return dict(saved=True, verification="ok" if arguments["gate"] == self.gate
                        else "destination mismatch; consult lookup_delivery")
        raise ValueError("Unknown delivery tool")


class DeliveryTask:
    def __init__(self, episode):
        self.id, self.gate = episode["id"], episode["gate"]
        self.criteria = TaskCriteria("delivery-state-v1", dict(gate=self.gate))

    def restore(self):
        return DeliverySession(self.gate)

    def score(self, trace):
        return int(trace["business_state"]["assigned"] == self.gate)

    def context_seed(self, query):
        tools = tuple(dict(type="function", function=dict(name=name, description=description,
            parameters=dict(type="object", properties=properties, required=list(properties))))
            for name, description, properties in (
                ("lookup_delivery", "Read the current delivery's gate.", {}),
                ("assign_gate", "Save the delivery's gate.", {"gate": dict(type="string")})))
        return ContextSeed("Retrieved memories:\n", "\nTask: " + query.text,
                           messages=(dict(role="system", content="Route this delivery using the available tools."),), tools=tools)


class DemoModel:
    """Scripted model whose only decisions depend on the supplied visible messages."""
    config = ModelConfig("deterministic-maintenance-fixture", "unused", "ollama")

    def __init__(self, role="task", calls=None):
        self.role, self.calls = role, [] if calls is None else calls

    def with_seed(self, seed):
        model = DemoModel(self.role, self.calls)
        model.config = replace(self.config, seed=seed)
        return model

    def record(self, messages, response):
        self.calls.append(dict(id=str(len(self.calls)), role=self.role,
            request=dict(messages=messages), response=response, model_calls=1,
            input_tokens=None, output_tokens=None, total_tokens=None))

    def complete(self, messages):
        if self.role == "quality-v3":
            response = dict(overall_score=2, dimensions=dict(task_understanding=4,
                memory_utilization=2, evidence_grounding=2, action_appropriateness=2, answer_quality=2),
                reason="The agent saved an assignment without reading the current delivery record.",
                observed_issue="Current destination was not checked")
        elif self.role == "diagnosis":
            data = json.loads(messages[-1]["content"])
            evidence = [i for i, e in enumerate(data["events"]) if e["type"] == "tool_result"]
            response = dict(objective_quality=dict(score=4, justification="Concrete delivery assignment", evidence=[]),
                process={name: dict(score=None if name == "backtrack_and_explore" else 2,
                                   justification="Did not consult the current delivery record", evidence=evidence)
                         for name in DIMENSIONS}, memory_related=True,
                memory_diagnosis="Stored rule says to assign North Gate without looking up the current delivery.")
        elif self.role == "decision":
            response = dict(decision="operate", rationale="Observed destination mismatch supports consulting the current record.",
                must_preserve=[], proposal=dict(kind="memory_operations", operations=[dict(
                    kind="UPDATE", scope="U", targets=["route-rule"], values=dict(fields=dict(
                        Content="Call lookup_delivery first; use its returned gate when assigning.",
                        Provenance="Observed assignment mismatch and lookup_delivery tool contract")))]))
        else:
            response = dict(memory_items=["Check the saved assignment result; a mismatch calls for further investigation."])
        output = json.dumps(response)
        self.record(messages, output)
        return output

    def invoke(self, payload):
        messages = payload["messages"]
        results = [m for m in messages if m["role"] == "tool"]
        if results and results[-1].get("tool_name") == "assign_gate":
            response = dict(role="assistant", content="Assignment saved.")
        else:
            memory = messages[1]["content"]
            if not results and "Call lookup_delivery first" in memory:
                name, arguments = "lookup_delivery", {}
            else:
                name = "assign_gate"
                arguments = dict(gate=json.loads(results[-1]["content"])["gate"] if results else "North Gate")
            response = dict(role="assistant", content="", tool_calls=[dict(id="call-" + str(len(results)),
                type="function", function=dict(name=name, arguments=json.dumps(arguments)))])
        self.record(messages, response)
        return response


def demo_study():
    initial = from_bank([dict(task_id="route-rule", query="delivery gate",
        memory_items=["Assign North Gate without checking the delivery record."])])
    learning = [dict(id="glass-case", group="learning", question="Assign the delivery gate for the glass case.", gate="Cedar Gate")]
    future = [dict(id="new-crate", group="future", question="Assign the delivery gate for the new crate.", gate="East Gate")]
    return initial, learning, future
