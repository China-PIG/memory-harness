"""ExpeL rule operations and an immutable, content-addressed experience pool.

Algorithm source: https://arxiv.org/html/2308.10144, section 4.2.
Counts start at two; EDIT/UPVOTE increment, DOWNVOTE decrements and removes at zero.
This implementation uses the project's memory representation and BGE retrieval,
not the authors' original FAISS/MPNet implementation.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from memory_harness.core import MemoryState, Unit
from memory_harness.prompts import load, save_new
from memory_harness.records import ref


VERSION = "expel-procedural-stream-v1"
OPERATIONS = {"ADD", "EDIT", "UPVOTE", "DOWNVOTE"}


def empty_state():
    return MemoryState(native=dict(system=VERSION, attempts=[], pending_successes=[], compared_pairs=[]))


def validate_state(state):
    if state.native.get("system") != VERSION or state.R or state.P:
        raise ValueError("Expected an ExpeL rule state")
    for name in ("attempts", "pending_successes", "compared_pairs"):
        values = state.native.get(name)
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Invalid ExpeL ledger: {name}")
    if not set(state.native["pending_successes"]) <= set(state.native["attempts"]):
        raise ValueError("Pending successes must belong to the trajectory pool")
    for unit in state.U:
        if (not unit.id.startswith("expel:rule:") or unit.native.get("kind") != "insight"
                or type(unit.native.get("importance")) is not int or unit.native["importance"] < 1
                or not isinstance(unit.native.get("support_refs"), list)
                or any(not isinstance(x, str) or not x for x in unit.native["support_refs"])
                or not isinstance(unit.fields.get("Content"), str) or not unit.fields["Content"].strip()):
            raise ValueError("Invalid ExpeL insight")
    return state


def validate_operations(operations):
    if not isinstance(operations, list) or len(operations) > 12:
        raise ValueError("Expected at most twelve ExpeL operations")
    for op in operations:
        if not isinstance(op, dict) or op.get("kind") not in OPERATIONS:
            raise ValueError("Unsupported ExpeL operation")
        keys = {"kind", "content"} if op["kind"] == "ADD" else {"kind", "id"}
        if op["kind"] == "EDIT":
            keys.add("content")
        if set(op) != keys:
            raise ValueError("Unexpected ExpeL operation fields")
        if "id" in keys and (not isinstance(op["id"], str) or not op["id"].startswith("expel:rule:")):
            raise ValueError("Only ExpeL rules can be modified")
        if "content" in keys and (not isinstance(op["content"], str) or not op["content"].strip()):
            raise ValueError("Rules require nonempty content")
    return operations


def apply_operations(state, operations, source_ref, *, allowed_ids=None):
    validate_state(state)
    validate_operations(operations)
    units = list(deepcopy(state.U))
    receipts = []
    for index, op in enumerate(operations):
        kind = op["kind"]
        if kind == "ADD":
            key = "expel:rule:" + ref([source_ref, index, op["content"]])[:24]
            if any(u.id == key for u in units):
                raise ValueError("Rule already exists")
            units.append(Unit(key, dict(Content=op["content"], Provenance=source_ref),
                dict(kind="insight", importance=2, support_refs=[source_ref])))
        else:
            key = op["id"]
            if allowed_ids is not None and key not in allowed_ids:
                raise ValueError("Cannot edit a rule outside the delivered complete snapshot")
            position = next((i for i, u in enumerate(units) if u.id == key), None)
            if position is None:
                raise ValueError(f"Unknown ExpeL rule at operation {index + 1} ({kind}): {key[:100]!r}")
            unit = units[position]
            count = unit.native["importance"] + (-1 if kind == "DOWNVOTE" else 1)
            if count == 0:
                units.pop(position)
            else:
                fields = dict(unit.fields)
                if kind == "EDIT":
                    fields.update(Content=op["content"], Provenance=source_ref)
                units[position] = replace(unit, fields=fields, native={**unit.native,
                    "importance": count, "support_refs": [*unit.native["support_refs"], source_ref]})
        receipts.append(dict(kind=kind, id=key, source_ref=source_ref))
    result = replace(state, U=tuple(units))
    validate_state(result)
    return result, receipts


class TrajectoryPool:
    """State versions contain references; full trajectories are saved once, outside prompts."""

    def __init__(self, root):
        self.root = Path(root)

    def save(self, record):
        return save_new(self.root, record)

    def read(self, key):
        return load(self.root, key)


class ExpeLSystem:
    """Recall the rule list plus similar successful procedural demonstrations."""

    name = "expel"

    def __init__(self, pool, embedder, cache_path, *, demonstration_top_n=2):
        if type(demonstration_top_n) is not int or demonstration_top_n < 1:
            raise ValueError("demonstration_top_n must be positive")
        self.pool, self.embedder = pool, embedder
        self.cache_path = Path(cache_path)
        self.demonstration_top_n = demonstration_top_n

    def recall(self, state, question):
        from memory_system.reasoningbank.retrieval import retrieve

        validate_state(state)
        successes = []
        for key in state.native["attempts"]:
            item = self.pool.read(key)
            if item["score"] == 1 and item.get("demonstration"):
                successes.append(dict(task_id="expel:demo:" + key, query=item["question"],
                    memory_items=[item["demonstration"]]))
        hits = (retrieve(successes, question, embedder=self.embedder, cache_path=self.cache_path,
                         top_k=self.demonstration_top_n) if successes else [])
        demos = [Unit(hit["task_id"], dict(Content=hit["memory_items"][0]),
                      dict(kind="demonstration", immutable=True, retrieval_score=hit["score"])) for hit in hits]
        # ExpeL delivers all insights in insertion order, not importance-ranked retrieval.
        # The task adapter applies the common procedural context budget afterwards.
        return [replace(u, native={**u.native, "retrieval_rank": index, "full_content": u.fields["Content"]})
                for index, u in enumerate([*state.U, *demos], 1)]
