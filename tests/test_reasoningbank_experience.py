import json
import unittest

from memory_system.reasoningbank.experience import (
    BASE_WRITER, historical_query, parse_items, task_messages, writer_messages,
)


class ReasoningBankExperienceTests(unittest.TestCase):
    def test_writing_input_uses_only_the_historical_session(self):
        session = "Session 17 | 2023/05/24\nuser: I upgraded my internet.\nassistant: Try a speed test."
        self.assertEqual(historical_query(session), "I upgraded my internet.")
        source = writer_messages(session, BASE_WRITER)[1]["content"]
        self.assertIn("Conversation date: 2023/05/24", source)
        self.assertIn("[1] user: I upgraded my internet.", source)
        self.assertIn("[2] assistant: Try a speed test.", source)

    def test_only_the_selected_experience_is_delivered_in_the_system_message(self):
        item = dict(title="Internet", description="An upgrade", content="Upgraded to 500 Mbps.", source_turns=[1])
        items = parse_items(json.dumps({"memory_items": [item]}), turn_count=2)
        messages = task_messages("What is the internet speed?", items, memory_chars=100)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertTrue(messages[0]["content"].endswith("Internet\nUpgraded to 500 Mbps."))
        self.assertEqual(messages[1]["content"], "What is the internet speed?")
        with self.assertRaises(ValueError):
            parse_items(json.dumps({"memory_items": [dict(item, source_turns=[3])]}), turn_count=2)
        with self.assertRaises(ValueError):
            task_messages("What is the internet speed?", items, memory_chars=5)
