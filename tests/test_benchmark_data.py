from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_harness import benchmark_data as data


def sample(index):
    return {
        "question_id": f"question-{index}",
        "question_type": "multi-session",
        "question": f"Question {index}?",
        "question_date": "2023/01/02",
        "haystack_dates": ["2023/01/01"],
        "haystack_session_ids": [f"sharegpt_src{index}_1"],
        "haystack_sessions": [[{"role": "user", "content": f"text {index}", "has_answer": True}]],
        "answer_session_ids": ["only the scorer sees this evidence"],
        "answer": "only the scorer sees this answer",
    }


class BenchmarkDataTest(unittest.TestCase):
    def test_redacts_support_fields_but_keeps_roles_time_and_every_turn(self):
        row = sample(1)
        row["haystack_session_ids"][0] = "answer_private_id"
        row["haystack_sessions"][0].append({"role": "assistant", "content": "Hello"})
        self.assertEqual(data._longmem_history(row), ["Session 1 | 2023/01/01\nuser: text 1\nassistant: Hello"])

    def test_session_families_and_masked_exact_duplicates(self):
        self.assertEqual(data._family("answer_ff014abc_abs_4"), "ff014abc")
        self.assertEqual(data._family("sharegpt_Test_0"), data._family("sharegpt_Test_10"))
        self.assertNotEqual(data._family("ultrachat_20"), data._family("ultrachat_21"))
        left, right = sample(1), sample(2)
        right["haystack_sessions"][0][0] = {"role": "user", "content": "Text    1"}
        keys = data._history_keys(left) & data._history_keys(right)
        self.assertEqual([kind for kind, _ in keys], ["session"])

    def test_split_is_order_invariant_disjoint_and_ignores_references(self):
        rows = [sample(i) for i in range(16)]
        rows[2]["haystack_session_ids"] = ["sharegpt_src1_2"]
        rows[3]["haystack_sessions"] = rows[2]["haystack_sessions"]
        rows[4]["question_id"] = "gpt4_" + rows[1]["question_id"] + "_abs"
        members, audit = data._longmem_split(rows)
        modified = deepcopy(rows[::-1])
        for row in modified:
            row.pop("answer")
            row.pop("answer_session_ids")
            for turns in row["haystack_sessions"]:
                for turn in turns:
                    turn.pop("has_answer", None)
        self.assertEqual((members, audit), data._longmem_split(modified))
        used = defaultdict(set)
        for row in rows:
            split = members[row["question_id"]]["split"]
            if split != "quarantine":
                used[split].update(data._history_keys(row))
        self.assertEqual(set(used), {"dev", "validation", "test"})
        for a in used:
            for b in used:
                if a != b:
                    self.assertTrue(used[a].isdisjoint(used[b]))
        self.assertEqual(len(members), len(rows))

    def test_locomo_session_order_speakers_dialogue_ids_and_captions(self):
        conversation = {"speaker_a": "Alex", "speaker_b": "Ben"}
        for n in (10, 2):
            conversation[f"session_{n}_date_time"] = f"May {n}"
            conversation[f"session_{n}"] = [
                {"speaker": "Ben", "dia_id": f"D{n}:1", "text": "photo",
                 "blip_caption": "a red boat", "query": "private image search terms"}
            ]
        history = data._locomo_history(conversation)
        self.assertEqual(history[0], "Session 2 | May 2\nParticipants: Alex and Ben\n"
                                     "[D2:1] Ben: photo [Image caption: a red boat]")
        self.assertTrue(history[1].startswith("Session 10 | May 10"))

    def test_streamed_record_larger_than_source_read_size(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "release.json"
            records = ["字" * ((1 << 20) + 1), 1, 2]
            path.write_text(json.dumps(records, ensure_ascii=False, indent=4), encoding="utf-8")
            self.assertEqual(list(data._rows(path)), records)
