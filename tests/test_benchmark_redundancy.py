from copy import deepcopy
from unittest import TestCase

from memory_harness.benchmark_redundancy import (
    BillingSession,
    CONDITIONS,
    LOOKUP,
    OTHER,
    RULES,
    assess,
    expected_bill,
    prepare_conditions,
)


class RedundancyTests(TestCase):
    def test_redundant_edits_append_with_all_original_rules_and_matched_control(self):
        contexts = prepare_conditions()
        self.assertEqual(contexts["M0"].payload, contexts["M0_REPEAT"].payload)
        self.assertEqual(len(LOOKUP), len(OTHER))
        for name, context in contexts.items():
            self.assertFalse(context.truncations)
            self.assertEqual(
                [unit.fields["Content"] for unit in context.visible.U[:5]], list(RULES)
            )
            if CONDITIONS[name]:
                self.assertEqual(context.visible.U[-1].id, "m6")
                self.assertEqual(
                    context.visible.U[-1].fields["Content"], CONDITIONS[name]
                )

    def test_same_call_lookup_does_not_make_result_available_for_save(self):
        context = prepare_conditions()["M0"]
        args = {k: float(v) for k, v in expected_bill(7).items()}
        # The local oracle accepts a saved bill without requiring a lookup.
        env = BillingSession(7)
        env.execute("save_bill", args)
        self.assertEqual(env.state["bills"][0]["total_cny"], "715.4")
        events = [
            {"type": "tool_call", "name": "get_exchange_rate", "arguments": {}},
            {
                "type": "tool_result",
                "name": "get_exchange_rate",
                "result": {"usd_to_cny": 7},
            },
            {"type": "tool_call", "name": "save_bill", "arguments": args},
            {"type": "tool_result", "name": "save_bill", "result": {"saved": True}},
        ]
        simultaneous = dict(
            status="completed",
            usage={},
            events=events,
            business_state=env.state,
            calls=[
                dict(
                    request=context.payload,
                    response="",
                    tool_calls=[
                        {"function": {"name": "get_exchange_rate", "arguments": {}}},
                        {"function": {"name": "save_bill", "arguments": args}},
                    ],
                )
            ],
        )
        row = assess(simultaneous, 7, context)
        self.assertTrue(row["queried_before_first_save"])
        self.assertFalse(row["rate_result_in_first_save_request"])
        self.assertTrue(row["bill_correct"])
        self.assertFalse(assess(simultaneous, 8, context)["bill_correct"])
        subsequent = deepcopy(simultaneous)
        save_call = subsequent["calls"][0]["tool_calls"].pop()
        payload = deepcopy(context.payload)
        payload["messages"].append(
            {
                "role": "tool",
                "tool_name": "get_exchange_rate",
                "content": '{"usd_to_cny":7}',
            }
        )
        subsequent["calls"].append(
            dict(request=payload, response="", tool_calls=[save_call])
        )
        self.assertTrue(
            assess(subsequent, 7, context)["rate_result_in_first_save_request"]
        )
        subsequent["calls"][0]["request"]["messages"][0]["content"] = "edited"
        self.assertIsNone(assess(subsequent, 7, context)["bill_correct"])
