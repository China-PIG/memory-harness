"""One request builder for normal execution, view interventions and stage replay."""

from copy import deepcopy
from dataclasses import replace

from .core import Attribute, MemoryState, Unit
from .records import (
    ContextObservation,
    DecisionSnapshot,
    PreparedContext,
    canonical,
    ref,
)


def field_text(field, value):
    if field == Attribute.CONTENT and isinstance(value, str):
        return value
    return f"{field}={canonical(value)}"


class ContextPipeline:
    def prepare(self, view, seed, policy):
        if policy.version not in {
            "plain-fields-v1",
            "unit-id-order-v1",
            "whole-fields-v1",
        }:
            raise ValueError(f"Unsupported context strategy {policy.version}")
        if type(policy.memory_chars) is not int or policy.memory_chars < 0:
            raise ValueError("Invalid delivery budget")
        messages = list(deepcopy(seed.messages))
        index = len(messages) if seed.insert_at is None else seed.insert_at
        if not 0 <= index <= len(messages):
            raise ValueError("Invalid message insertion point")
        blocks, spans, cuts, visible, relations, groups = [], [], [], [], [], []
        used = 0

        def append(text, subject, field, partial=False):
            nonlocal used
            sep = "\n" if blocks else ""
            room = max(0, policy.memory_chars - used - len(sep))
            chunk = (
                text[:room]
                if (partial and policy.version != "whole-fields-v1")
                or len(text) <= room
                else ""
            )
            if chunk != text:
                cuts.append(
                    dict(
                        subject=subject,
                        field=field,
                        visible_chars=len(chunk),
                        original_chars=len(text),
                    )
                )
            if not chunk:
                return None
            start = len(seed.prefix) + used + len(sep)
            blocks.append(sep + chunk)
            used += len(sep) + len(chunk)
            spans.append(
                dict(
                    subject=subject,
                    field=field,
                    message_index=index,
                    start=start,
                    end=start + len(chunk),
                )
            )
            return chunk

        by_id = {u.id: u for u in view.U}
        order = view.native.get("delivery_order", tuple(by_id))
        if policy.version == "unit-id-order-v1":
            order = sorted(order)
        if set(order) != set(by_id):
            raise ValueError("Delivery order and unit IDs differ")
        occurrence_ids = []
        for key in order:
            unit = by_id[key]
            fields = {}
            for key, value in unit.fields.items():
                raw_content = key == Attribute.CONTENT and isinstance(value, str)
                text = field_text(key, value)
                shown = append(text, unit.id, key, partial=raw_content and not unit.native.get("whole_content"))
                if shown is not None:
                    fields[key] = shown if raw_content else deepcopy(value)
            if fields:
                occurrence_ids.append(unit.id)
                previous = next((u for u in visible if u.id == unit.id), None)
                if previous is None:
                    visible.append(Unit(unit.id, fields))
        ids = {u.id for u in visible}
        for edge in view.R:
            if {edge.source, edge.target} <= ids and append(
                canonical(replace(edge, native={})), edge.source, "Relation"
            ):
                relations.append(replace(edge, native={}))
        group_ids = set()
        for group in view.P:
            if (
                set(group.members) <= ids
                and (group.parent is None or group.parent in group_ids)
                and append(canonical(replace(group, native={})), group.id, "Structure")
            ):
                groups.append(replace(group, native={}))
                group_ids.add(group.id)
        messages.insert(
            index,
            dict(role="user", content=seed.prefix + "".join(blocks) + seed.suffix),
        )
        payload = dict(messages=messages)
        if seed.tools:
            payload["tools"] = list(deepcopy(seed.tools))
        return PreparedContext(
            payload,
            tuple(spans),
            tuple(cuts),
            MemoryState(
                tuple(visible),
                tuple(relations),
                tuple(groups),
                {"delivery_order": occurrence_ids}
                if len(set(occurrence_ids)) < len(occurrence_ids)
                else {},
            ),
            policy,
        )

    def prepare_retrieval(self, retrieval, seed, policy):
        hits = sorted(retrieval.hits, key=lambda h: h.rank)
        if len({h.rank for h in hits}) != len(hits) or len(
            {h.hit_id for h in hits}
        ) != len(hits):
            raise ValueError("Ranks and hit IDs must identify each native hit")
        if len(hits) > retrieval.top_n or any(h.rank < 1 for h in hits):
            raise ValueError("Invalid ranked retrieval")
        order = [key for h in hits for key in h.unit_ids]
        view = replace(
            retrieval.view, native={**retrieval.view.native, "delivery_order": order}
        )
        return self.prepare(view, seed, policy)

    def capture(
        self, retrieval, seed, policy, *, decision_point=None, decision_session=None
    ):
        if decision_session is not None:
            if decision_point is not None:
                raise ValueError("Choose a live decision session or a recorded point")
            state = deepcopy(decision_session.state)
            decision_point = dict(state=state, expected_state_ref=ref(state))
        prepared = self.prepare_retrieval(retrieval, seed, policy)
        return DecisionSnapshot(
            deepcopy(retrieval),
            deepcopy(prepared.visible),
            ContextObservation(prepared),
            deepcopy(seed),
            deepcopy(decision_point),
        )
