"""The per-request cache line reports prompt, cached and new tokens plus prefix
hashes, without any prompt text and without needing --log-requests."""

import unittest
from unittest import mock

from sglang.srt.entrypoints.openai.usage_processor import build_llama_timings
from sglang.srt.observability.request_logger import (
    RequestLogger,
    prompt_prefix_hashes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestRequestLoggerCacheUsage(CustomTestCase):
    def _line(self, *args) -> str:
        logger = RequestLogger(
            log_requests=False,
            log_requests_level=1,
            log_requests_format="text",
            log_requests_target=None,
        )
        target = mock.Mock()
        logger.targets = [target]
        logger.log_cache_usage(*args)
        return target.info.call_args.args[0] if target.info.called else ""

    def test_line_has_counts_and_no_prompt_text(self):
        hashes = prompt_prefix_hashes("private prompt", [1, 2, 3])
        line = self._line("r1", 101263, 100800, {"type": "stop"}, hashes)
        self.assertIn(
            "CacheUsage: rid=r1 prompt=101263 cached=100800 new=463 finish=stop", line
        )
        self.assertNotIn("private", line)

    def test_queued_abort_has_unknown_counts(self):
        line = self._line("r1", None, None, {"type": "abort"}, None)
        self.assertIn("prompt=- cached=- new=- finish=abort", line)

    def test_health_checks_are_not_logged(self):
        self.assertEqual(self._line("HEALTH_CHECK_1", 6, 0, {"type": "stop"}, None), "")

    def test_hashes_show_how_deep_two_prompts_agree(self):
        text = "s" * 2048
        a = prompt_prefix_hashes(text + "a", [1] * 40000).split()
        b = prompt_prefix_hashes(text + "b", [1] * 9000 + [2] * 31000).split()
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[2], b[2])
        self.assertTrue(prompt_prefix_hashes(text, [1]).endswith("_tokens=-"))

    def test_llama_timings_prompt_n_excludes_cached_tokens(self):
        """llama.cpp readers compute the prompt as prompt_n + cache_n."""
        timings = build_llama_timings(
            {
                "e2e_latency": 3.0,
                "prefill_latency": 1.0,
                "decode_latency": 2.0,
                "prompt_tokens": 101263,
                "cached_tokens": 100800,
                "completion_tokens": 10,
            }
        )
        self.assertEqual(timings["cache_n"], 100800)
        self.assertEqual(timings["prompt_n"], 463)
        self.assertAlmostEqual(timings["prompt_per_second"], 463.0)


if __name__ == "__main__":
    unittest.main()
