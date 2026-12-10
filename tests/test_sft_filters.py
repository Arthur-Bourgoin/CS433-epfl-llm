from copy import deepcopy
import sys
import unittest
from unittest.mock import Mock, patch

from nanochat.datapipe import load_filter
from sft_filters import _tokenizer, keep_supervision_1024_005_010


class SupervisionFilterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(_tokenizer.cache_clear)
        _tokenizer.cache_clear()
        self.document = {"messages": [{"role": "user", "content": "Fixture"}]}

    def decision(self, length, retained, full, truncated, expected, needs_full=False):
        original = deepcopy(self.document)
        tokenizer = Mock()
        tokenizer.render_conversation.return_value = (None, [1] + [1] * full)
        with patch("sft_filters._tokenizer", return_value=tokenizer):
            with patch("sft_filters.conversation_counts", return_value=(length, retained, truncated)) as count:
                self.assertIs(keep_supervision_1024_005_010(self.document, {}), expected)
        count.assert_called_once_with(tokenizer, self.document, 1025)
        self.assertEqual(self.document, original)
        if needs_full:
            tokenizer.render_conversation.assert_called_once_with(self.document, max_tokens=sys.maxsize)
        else:
            tokenizer.render_conversation.assert_not_called()

    def test_short_circuits_zero_high_density_and_complete_rows(self):
        self.decision(1025, 0, 0, False, False)
        self.decision(1025, 0, 400, True, False)
        self.decision(1025, 52, 2000, True, True)
        self.decision(512, 1, 1, False, True)
        self.decision(1020, 51, 2000, True, True)  # synthetic counts exactly at 5%

    def test_strict_low_density_and_retention_thresholds(self):
        # The added leading 1 in the mocked mask must not be a target.
        self.decision(1025, 51, 510, True, True, needs_full=True)   # exactly 10%
        self.decision(1025, 51, 511, True, False, needs_full=True)  # just below
        self.decision(1025, 51, 509, True, True, needs_full=True)   # just above

    def test_hook_and_per_process_tokenizer_reuse(self):
        self.assertIs(load_filter("sft_filters:keep_supervision_1024_005_010"), keep_supervision_1024_005_010)
        with patch("sft_filters.get_tokenizer") as get:
            self.assertIs(_tokenizer(), _tokenizer())
            get.assert_called_once()
