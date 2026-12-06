from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase, mock

from memory_harness import benchmark_transport as transport
from memory_system.reasoningbank import retrieval


def _experiment_worker(root, state, ready, start, results):
    def local_transport(endpoint, body, *, credential, timeout):
        begin = monotonic()
        sleep(0.8)
        results.put((begin, monotonic(), body["input"][0], credential, timeout))
        return {"id": body["input"][0]}

    def dispatch(index):
        body = {"model": "bge-m3", "input": [f"{root}:{index}"], "encoding_format": "float"}
        result = retrieval.post_json(retrieval.BgeConfig.endpoint, body, credential="fixture", timeout=12)
        assert result["id"] == body["input"][0]

    with (
        mock.patch.object(transport, "_state_path", return_value=state),
        mock.patch.object(retrieval, "post_json", local_transport),
        transport.bge_pacing(root, interval=0.5),
    ):
        ready.put(root)
        if not start.wait(15):
            raise RuntimeError("Workers failed to start")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(dispatch, range(2)))


class BgePacingTests(TestCase):
    def test_independent_experiments_and_threads_share_one_dispatch_limit(self):
        mp = get_context("spawn")
        ready, results, start = mp.Queue(), mp.Queue(), mp.Event()
        with TemporaryDirectory() as tmp:
            state = Path(tmp) / "dispatch.lock"
            workers = [
                mp.Process(
                    target=_experiment_worker, args=(str(Path(tmp) / name), state, ready, start, results)
                )
                for name in ("experiment", "different-copy")
            ]
            try:
                for worker in workers:
                    worker.start()
                for _ in workers:
                    ready.get(timeout=15)
                start.set()
                events = sorted(results.get(timeout=15) for _ in range(4))
                for worker in workers:
                    worker.join(timeout=10)
                    self.assertEqual(worker.exitcode, 0)
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=10)
        intervals = [b[0] - a[0] for a, b in zip(events, events[1:])]
        self.assertGreaterEqual(min(intervals), 0.48)
        self.assertTrue(any(b[0] < a[1] for a, b in zip(events, events[1:])))
        self.assertEqual(len({e[2] for e in events}), 4)
        self.assertTrue(all(event[3:] == ("fixture", 12) for event in events))

    def test_targeting_nested_scopes_and_failures(self):
        backend = mock.Mock(side_effect=RuntimeError("provider failure"))
        with (
            mock.patch.object(retrieval, "post_json", backend),
            mock.patch.object(transport, "_await_slot") as slot,
        ):
            with self.assertRaises(ValueError), transport.bge_pacing(interval=0.01):
                pass
            with transport.bge_pacing("first"):
                with transport.bge_pacing("copy", 0.8):
                    for endpoint, model in (
                        ("https://irrelevant.invalid", "bge-m3"),
                        (retrieval.BgeConfig.endpoint, "different"),
                        (retrieval.BgeConfig.endpoint, "bge-m3"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "provider failure"):
                            retrieval.post_json(endpoint, {"model": model}, timeout=10)
                with self.assertRaisesRegex(RuntimeError, "provider failure"):
                    retrieval.post_json(retrieval.BgeConfig.endpoint, {"model": "bge-m3"}, timeout=10)
            self.assertIs(retrieval.post_json, backend)
        self.assertEqual([call.args[1] for call in slot.call_args_list], [1_100_000_000, 1_100_000_000])
        self.assertEqual(backend.call_count, 4)

    def test_quota_response_temporarily_blocks_other_processes_and_is_not_retried(self):
        mp = get_context("spawn")
        with TemporaryDirectory() as tmp:
            state = Path(tmp) / "ledger"
            for message, seconds in (("100 per minute", 65), ("4 per second", 2), ("unknown", 65)):
                with self.subTest(message=message):
                    # This is a previous two-column ledger, populated on the same fake monotonic clock.
                    state.write_text("80000000000 1100000000\n")
                    worker = mp.Process(target=_receive_429, args=(state, message))
                    worker.start()
                    worker.join(timeout=10)
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=10)
                        self.fail("HTTP 429 handling must return immediately")
                    self.assertEqual(worker.exitcode, 0)
                    # A second process sees the cooldown even after the first process exits.
                    now = [101_000_000_000]
                    waits = []

                    def advance(duration):
                        waits.append(duration)
                        now[0] += round(duration * 1e9)

                    with (
                        mock.patch.object(transport, "monotonic_ns", side_effect=lambda: now[0]),
                        mock.patch.object(transport, "sleep", side_effect=advance),
                    ):
                        transport._await_slot(state, 1_100_000_000)
                    self.assertEqual(waits, [seconds - 1])

    def test_waiters_recheck_concurrently_extended_cooldowns(self):
        with TemporaryDirectory() as tmp:
            state = Path(tmp) / "ledger"
            state.write_text("100000000000 1100000000 102000000000\n")
            now = [100_000_000_000]
            waits = []

            def advance(duration):
                waits.append(duration)
                now[0] += round(duration * 1e9)
                if len(waits) == 1:
                    transport._apply_cooldown(state, 1_100_000_000, 65_000_000_000)
                    transport._apply_cooldown(state, 1_100_000_000, 2_000_000_000)

            with (
                mock.patch.object(transport, "monotonic_ns", side_effect=lambda: now[0]),
                mock.patch.object(transport, "sleep", side_effect=advance),
            ):
                transport._await_slot(state, 1_100_000_000)
            self.assertEqual(waits, [2, 65])

    def test_opt_in_retry_observes_cooldown_and_keeps_both_call_records(self):
        limited = RuntimeError("HTTP 429: Too many requests, 100 per minute")
        result = {"model": "bge-m3", "data": [{"index": 0, "embedding": [1.0, 0.0]}]}
        backend = retrieval.BgeM3("fixture")
        backend.dimensions = 2
        now = [100_000_000_000]
        waits = []

        def advance(duration):
            waits.append(duration)
            now[0] += round(duration * 1e9)

        with TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger"
            ledger.write_text("98000000000 1100000000\n")
            with (
                mock.patch.object(transport, "_state_path", return_value=ledger),
                mock.patch.object(transport, "monotonic_ns", side_effect=lambda: now[0]),
                mock.patch.object(transport, "sleep", side_effect=advance),
                mock.patch.object(retrieval, "post_json", side_effect=[limited, result]) as send,
            ):
                self.assertEqual(transport.RetryingBge(backend).embed(["query"]), [[1.0, 0.0]])
        self.assertEqual(waits, [65])
        self.assertEqual(send.call_args_list, [send.call_args] * 2)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(backend.calls[0]["error"], str(limited))
        self.assertNotIn("error", backend.calls[1])

    def test_opt_in_retry_pauses_after_three_429s_and_leaves_403_terminal(self):
        backend = retrieval.BgeM3("fixture")
        for error, expected_error, attempts in (
            (RuntimeError("HTTP 429: quota"), transport.BgeRateLimitExhausted, 3),
            (RuntimeError("HTTP 403: rejected"), RuntimeError, 1),
        ):
            with self.subTest(error=str(error)):
                with (
                    mock.patch.object(transport, "_await_slot"),
                    mock.patch.object(transport, "_apply_cooldown"),
                    mock.patch.object(retrieval, "post_json", side_effect=error) as send,
                ):
                    with self.assertRaises(expected_error):
                        transport.RetryingBge(backend).embed(["query"])
                self.assertEqual(send.call_count, attempts)


def _receive_429(state, quota):
    error = RuntimeError(
        'HTTP 429: {"error":{"code":"ModelArts.81101","message":"Too many requests, '
        f'the rate limit is {quota}."}}}}'
    )
    backend = mock.Mock(side_effect=error)
    with (
        mock.patch.object(transport, "_state_path", return_value=state),
        mock.patch.object(transport, "monotonic_ns", return_value=100_000_000_000),
        mock.patch.object(
            transport, "sleep", side_effect=AssertionError("429 handler performed a retry or slept")
        ),
        mock.patch.object(retrieval, "post_json", backend),
        transport.bge_pacing("another experiment"),
    ):
        try:
            retrieval.post_json(retrieval.BgeConfig.endpoint, {"model": "bge-m3"})
        except RuntimeError as exc:
            assert exc is error
        else:
            raise AssertionError("429 must propagate")
    backend.assert_called_once()
