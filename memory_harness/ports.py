"""Injectable task environments, policies and processing interfaces."""

from typing import Protocol
from .records import DecisionSnapshot, PreparedContext


class ProposalPolicy(Protocol):
    artifact: dict

    def decide(self, snapshot: DecisionSnapshot) -> str: ...


class Environment(Protocol):
    state: dict

    def execute(self, name: str, arguments: dict) -> object: ...


class Task(Protocol):
    id: str

    def restore(self) -> Environment: ...
    def score(self, run: dict) -> float: ...


class AgentClient(Protocol):
    def run(
        self, context: PreparedContext, session: Environment, pair_key: str, arm: str
    ) -> dict: ...
