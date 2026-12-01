"""Versioned full memory states and persistent application of existing operations."""

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

from .core import Attribute, MemoryState, Operation, Unit
from .context import ContextPipeline
from .policies import compile_plan
from .prompts import load, save_new
from .records import ContextPolicy, plain, ref, restore_state
from .view import ViewEditor


@dataclass(frozen=True)
class MemoryVersion:
    state: MemoryState
    policy: ContextPolicy = ContextPolicy()


class MemoryArchive:
    """Content addressed immutable versions; branch heads live in study receipts."""

    def __init__(self, path):
        self.path = Path(path)

    def save(self, version):
        return save_new(self.path, plain(version))

    def read(self, key):
        raw = load(self.path, key)
        return MemoryVersion(restore_state(raw["state"]), ContextPolicy(**raw["policy"]))


def from_bank(rows, policy=ContextPolicy()):
    from memory_system.reasoningbank.retrieval import validate_bank

    validate_bank(rows)
    return MemoryVersion(MemoryState(tuple(
        Unit(str(row["task_id"]), {Attribute.CONTENT: "\n\n".join(row["memory_items"])},
             dict(query=row["query"], source_record=deepcopy(row))) for row in rows)), policy)


def append_experience(version, episode_id, question, items, source_ref):
    if not isinstance(items, list) or not 1 <= len(items) <= 3 or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError("An episode must produce one to three nonempty experience items")
    key = "episode:" + episode_id
    if any(u.id == key for u in version.state.U):
        raise ValueError("Episode is already in memory")
    unit = Unit(key, {Attribute.CONTENT: "\n\n".join(items), Attribute.PROVENANCE: source_ref},
                dict(query=question, episode_id=episode_id))
    return replace(version, state=replace(version.state, U=(*version.state.U, unit)))


def apply_decision(version, snapshot, decision):
    """Validate at the delivered boundary, then edit full records (never truncated copies)."""
    compile_plan(decision, snapshot, ContextPipeline(), ViewEditor())
    proposal = decision.get("proposal")
    if not proposal:
        return version
    if proposal["kind"] == "context_policy_change":
        return replace(version, policy=replace(version.policy, **{
            k: v for k, v in proposal.items() if k != "kind"}))
    state = deepcopy(version.state)
    for item in proposal["operations"]:
        operation = Operation(**item)
        # A visible partial record is not permission to silently overwrite its unseen suffix.
        if operation.kind in {"UPDATE", "DELETE", "SPLIT", "MERGE"}:
            full = {u.id: u for u in state.U}
            visible = {u.id: u for u in snapshot.memory.U}
            for key in operation.targets:
                if key in full and key in visible and any(
                    full[key].fields.get(field) != value for field, value in visible[key].fields.items()
                ):
                    raise ValueError("Cannot destructively edit a truncated record; use a sourced ADD")
        state, _ = ViewEditor().apply(state, operation)
    state = replace(state, U=tuple(replace(u, native={**u.native, "query": u.native.get("query", snapshot.retrieval.query.text)})
                                   for u in state.U))
    return replace(version, state=state)


def transplant(before, after, current):
    """Apply a verified historical patch to the current bank; reject stale/conflicting edits."""
    old, new, live = ({u.id: u for u in v.state.U} for v in (before, after, current))
    changed = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    for key in changed:
        if live.get(key) != old.get(key):
            raise ValueError(f"Memory changed since episode capture: {key}")
    for field in ("R", "P", "native"):
        if getattr(before.state, field) != getattr(after.state, field) and getattr(current.state, field) != getattr(before.state, field):
            raise ValueError(f"Memory structure changed since capture: {field}")
    if before.policy != after.policy and current.policy != before.policy:
        raise ValueError("Delivery policy changed since capture")
    units = [new[u.id] if u.id in changed else u for u in current.state.U
             if u.id not in changed or u.id in new]
    # Preserve insertion anchors, including when newer unrelated episodes have
    # since been appended to the current bank (native score ties use this order).
    for index, unit in enumerate(after.state.U):
        if unit.id in old:
            continue
        positions = {u.id: i for i, u in enumerate(units)}
        following = next((u.id for u in after.state.U[index + 1:] if u.id in positions), None)
        previous = next((u.id for u in reversed(after.state.U[:index]) if u.id in positions), None)
        position = (positions[following] if following is not None else
                    positions[previous] + 1 if previous is not None else len(units))
        units.insert(position, unit)
    state = MemoryState(tuple(units), *(
        getattr(after.state, field) if getattr(before.state, field) != getattr(after.state, field)
        else getattr(current.state, field) for field in ("R", "P", "native")))
    from .view import validate
    validate(state)
    return MemoryVersion(state, after.policy if after.policy != before.policy else current.policy)
