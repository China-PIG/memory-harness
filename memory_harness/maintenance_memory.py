"""Versioned full memory states and persistent application of existing operations."""

from dataclasses import dataclass, replace
from pathlib import Path

from .core import Attribute, MemoryState, Unit
from .prompts import load, save_new
from .records import ContextPolicy, plain, ref, restore_state


@dataclass(frozen=True)
class MemoryVersion:
    state: MemoryState
    policy: ContextPolicy = ContextPolicy()
    delivery: str = "native"


class MemoryArchive:
    """Content addressed immutable versions; branch heads live in study receipts."""

    def __init__(self, path, *, partitioned=False):
        self.path = Path(path)
        self.partitioned = partitioned

    def save(self, version):
        return save_new(self.path, self.refs(version) if self.partitioned else plain(version))

    def refs(self, version):
        return dict(bank_ref=save_new(self.path / "banks", plain(version.state)),
                    policy_ref=save_new(self.path / "policies", dict(context=plain(version.policy),
                                                                      delivery=version.delivery)))

    def read(self, key):
        raw = load(self.path, key)
        if "state" in raw:
            return MemoryVersion(restore_state(raw["state"]), ContextPolicy(**raw["policy"]),
                                 raw.get("delivery", "native"))
        bank = load(self.path / "banks", raw["bank_ref"])
        policy = load(self.path / "policies", raw["policy_ref"])
        return MemoryVersion(restore_state(bank), ContextPolicy(**policy["context"]), policy["delivery"])

    def rollback(self, current_ref, previous_ref, component):
        current, previous = self.read(current_ref), self.read(previous_ref)
        if component == "bank":
            version = replace(current, state=previous.state)
        elif component == "policy":
            version = replace(current, policy=previous.policy, delivery=previous.delivery)
        else:
            raise ValueError("Expected bank or policy")
        return self.save(version)


def append_experience(version, episode_id, question, items, source_ref):
    if not isinstance(items, list) or not 1 <= len(items) <= 3 or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError("An episode must produce one to three nonempty experience items")
    key = "episode:" + episode_id
    if any(u.id == key for u in version.state.U):
        raise ValueError("Episode is already in memory")
    unit = Unit(key, {Attribute.CONTENT: "\n\n".join(items), Attribute.PROVENANCE: source_ref},
                dict(query=question, episode_id=episode_id))
    return replace(version, state=replace(version.state, U=(*version.state.U, unit)))
