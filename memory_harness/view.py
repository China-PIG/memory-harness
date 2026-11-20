"""Transactional edits to a delivered view. No backend handles enter this module."""

from copy import deepcopy
from dataclasses import replace

from .core import (
    Attribute,
    Capability,
    Kind,
    MemoryState,
    Organization,
    Relation,
    Scope,
    UNIT_FIELDS,
    Unit,
    observed_labels,
)


def validate(state):
    ids = {u.id for u in state.U}
    groups = {g.id: g for g in state.P}
    if len(groups) != len(state.P) or ids.intersection(groups):
        raise ValueError("Group and unit IDs must be unique")
    for e in state.R:
        if e.source not in ids or e.target not in ids or not e.kind:
            raise ValueError("Invalid relation")
    for group in state.P:
        if set(group.members) - ids or len(set(group.members)) != len(group.members):
            raise ValueError("Invalid organization members")
        seen = {group.id}
        parent = group.parent
        while parent is not None:
            if parent not in groups or parent in seen:
                raise ValueError("Missing or cyclic parent group")
            seen.add(parent)
            parent = groups[parent].parent


class UnchangedOperation(ValueError):
    """A valid operation produced no state or policy change."""


class ViewEditor:
    def capabilities(self):
        return tuple(
            Capability(k, s, tuple(UNIT_FIELDS) if s == Scope.UNIT else ())
            for k in Kind
            for s in (
                (Scope.RELATION, Scope.ORGANIZATION)
                if k in (Kind.LINK, Kind.UNLINK)
                else (Scope.UNIT,)
            )
        )

    def apply(self, before, op):
        if (op.kind, op.scope) not in {(c.kind, c.scope) for c in self.capabilities()}:
            raise NotImplementedError("Unsupported operation and scope")
        state = deepcopy(before)
        validate(state)
        units, edges, groups = list(state.U), list(state.R), list(state.P)
        by_id = {u.id: u for u in units}
        v, targets = op.values, op.targets
        key = targets[0]
        allowed = {
            Kind.ADD: {"fields", "position"},
            Kind.UPDATE: {"fields", "remove"},
            Kind.DELETE: {"references", "memberships", "relations"},
            Kind.SPLIT: {"references", "units", "memberships", "relations"},
            Kind.MERGE: {"references", "units", "memberships", "relations"},
            Kind.LINK: {"type", "fields"}
            if op.scope == Scope.RELATION
            else {"type", "ordered"},
            Kind.UNLINK: {"type", "fields"} if op.scope == Scope.RELATION else set(),
        }[op.kind]
        if v.keys() - allowed:
            raise ValueError("Unrecognized parameters for operation scope")
        if op.kind in (Kind.ADD, Kind.UPDATE) and not isinstance(v.get("fields"), dict):
            raise ValueError("fields must be a mapping")
        if "references" in v and v["references"] not in ("drop", "replace"):
            raise ValueError("Invalid reference handling")

        if len(targets) != len(set(targets)) and op.scope != Scope.RELATION:
            raise ValueError("Duplicate targets")
        if op.kind in (Kind.LINK, Kind.UNLINK):
            if len(targets) != 2:
                raise ValueError("A link requires two endpoints")
            add = op.kind == Kind.LINK
            if op.scope == Scope.RELATION:
                edge = Relation(key, v["type"], targets[1], fields=v.get("fields", {}))
                if add == (edge in edges):
                    raise ValueError("Relation already present or missing")
                if add:
                    edges.append(edge)
                else:
                    edges.remove(edge)
            else:
                g = next((g for g in groups if g.id == key), None)
                if g is None and add and "type" in v:
                    g = Organization(key, v["type"], ordered=v.get("ordered", False))
                    groups.append(g)
                if g is None or add == (targets[1] in g.members):
                    raise ValueError("Missing group or invalid membership change")
                members = list(g.members)
                if add:
                    members.append(targets[1])
                else:
                    members.remove(targets[1])
                groups[groups.index(g)] = replace(g, members=tuple(members))
        elif op.kind in (Kind.ADD, Kind.UPDATE):
            if len(targets) != 1:
                raise ValueError("Expected one target")
            fields = {Attribute(k): x for k, x in v["fields"].items()}
            if op.kind == Kind.ADD:
                if key in by_id or not fields.get(Attribute.PROVENANCE):
                    raise ValueError("ADD requires a new ID and source")
                pos = v["position"]
                if type(pos) is not int or not 0 <= pos <= len(units):
                    raise ValueError("Invalid delivery position")
                units.insert(pos, Unit(key, fields))
            else:
                old = by_id[key]
                merged = dict(old.fields)
                for k in v.get("remove", []):
                    if k in fields:
                        raise ValueError("Cannot remove and set the same field")
                    del merged[Attribute(k)]
                merged.update(fields)
                units[units.index(old)] = replace(old, fields=merged)
        else:
            if op.kind != Kind.MERGE and len(targets) != 1:
                raise ValueError("Expected one target")
            if op.kind == Kind.MERGE and len(targets) < 2:
                raise ValueError("MERGE requires multiple units")
            position = min(units.index(by_id[k]) for k in targets)
            units = [u for u in units if u.id not in targets]
            new = []
            if op.kind in (Kind.SPLIT, Kind.MERGE):
                new = [Unit(u["id"], u["fields"]) for u in v["units"]]
                if (
                    op.kind == Kind.SPLIT
                    and len(new) < 2
                    or op.kind == Kind.MERGE
                    and len(new) != 1
                    or any(
                        u.id in by_id or not u.fields.get(Attribute.PROVENANCE)
                        for u in new
                    )
                ):
                    raise ValueError(
                        "Replacement units require fresh IDs, provenance and correct cardinality"
                    )
                units[position:position] = new
            related = [e for e in edges if e.source in targets or e.target in targets]
            affected = [g for g in groups if set(g.members).intersection(targets)]
            if related or affected:
                if v.get("references") not in ("drop", "replace"):
                    raise ValueError("Explicit reference handling required")
                edges = [e for e in edges if e not in related]
                groups = [
                    replace(g, members=tuple(k for k in g.members if k not in targets))
                    for g in groups
                ]
                if v["references"] == "replace":
                    edges.extend(Relation(**e) for e in v["relations"])
                    for gid, members in v["memberships"].items():
                        g = next((x for x in affected if x.id == gid), None)
                        if g is None:
                            raise ValueError("Unrelated group")
                        groups[[x.id for x in groups].index(gid)] = replace(
                            g, members=tuple(members)
                        )
        if "delivery_order" in state.native:
            order = list(state.native["delivery_order"])
            if op.kind == Kind.ADD:
                order.insert(v["position"], key)
            elif op.kind in (Kind.DELETE, Kind.SPLIT, Kind.MERGE):
                i = min(order.index(target) for target in targets)
                order = [target for target in order if target not in targets]
                order[i:i] = [u.id for u in new]
            state.native["delivery_order"] = order
        after = MemoryState(tuple(units), tuple(edges), tuple(groups), state.native)
        validate(after)
        if after == before:
            raise UnchangedOperation("Operation has no actual delta")
        return after, dict(
            operation=op,
            before=before,
            after=after,
            scope="delivered_view",
            labels=observed_labels(op, before, after).to_dict(),
            structure="pass",
            id_mapping=(
                {k: [u.id for u in new] for k in targets}
                if op.kind in (Kind.DELETE, Kind.SPLIT, Kind.MERGE)
                else {k: [k] for k in targets}
            ),
            surviving_exact_copies=(
                {
                    k: [
                        u.id
                        for u in after.U
                        if Attribute.CONTENT in by_id[k].fields
                        and u.fields.get(Attribute.CONTENT)
                        == by_id[k].fields[Attribute.CONTENT]
                    ]
                    for k in targets
                }
                if op.kind == Kind.DELETE
                else {}
            ),
            semantic_basis="No independent semantic or conflict assessment",
        )
