from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_system.reasoningbank.retrieval import BgeM3, retrieve


class BgeTests(TestCase):
    def test_vector_mapping_cache_and_current_bank_membership(self):
        model = BgeM3("unused-test-key")
        requested = []

        def post(endpoint, body, *, credential, timeout):
            self.assertEqual(endpoint, "https://api.modelarts-maas.com/v1/embeddings")
            self.assertEqual(body["model"], "bge-m3")
            requested.append(body["input"])
            data = []
            for i, text in enumerate(body["input"]):
                vector = [1, 0] if text in ("cancel", "cancel my order") else [0, 1]
                data.append({"index": i, "embedding": vector + [0] * 1022})
            return {"model": "bge-m3", "data": data[::-1]}

        old = {"task_id": "A", "query": "cancel", "memory_items": ["Find the order"]}
        other = {
            "task_id": "B",
            "query": "calendar",
            "memory_items": ["Edit the event"],
        }
        with (
            TemporaryDirectory() as tmp,
            patch("memory_system.reasoningbank.retrieval.post_json", post),
        ):
            cache = Path(tmp) / "index.sqlite"

            def query(rows):
                return retrieve(
                    rows, "cancel my order", embedder=model, cache_path=cache
                )

            self.assertEqual(query([other, old])[0]["task_id"], "A")
            self.assertEqual(
                query([dict(old, memory_items=["Check status"])])[0]["memory_items"],
                ["Check status"],
            )
            self.assertEqual(
                requested,
                [["calendar", "cancel"], ["cancel my order"], ["cancel my order"]],
            )
            edited = dict(old, query="appointment")
            self.assertEqual(query([edited])[0]["score"], 0)
            self.assertEqual(requested[-2:], [["appointment"], ["cancel my order"]])

    def test_wrong_vector_space_is_rejected(self):
        model = BgeM3("unused-test-key")
        for response in (
            {"model": "different", "data": []},
            {"model": "bge-m3", "data": [{"index": 1, "embedding": [1] * 1024}]},
            {"model": "bge-m3", "data": [{"index": 0, "embedding": [1]}]},
            {"model": "bge-m3", "data": [{"index": 0, "embedding": [0] * 1024}]},
        ):
            with (
                self.subTest(),
                patch(
                    "memory_system.reasoningbank.retrieval.post_json",
                    return_value=response,
                ),
            ):
                with self.assertRaises(ValueError):
                    model.embed(["q"])
