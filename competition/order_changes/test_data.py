"""Check synthetic dialogue labels, replay, and split isolation."""

import json
import random
import unittest

from data import SCENARIOS, build_row, build_split, verify_splits


class OrderChangesDataTests(unittest.TestCase):
    def test_labels_follow_final_instructions(self):
        expected = {
            ("first", "replacement"): ("express", None, None),
            ("first", "other"): ("standard", None, True),
            (): (None, None, None),
            ("other", "first", "withdrawal"): (None, None, True),
            ("first", "other", "third"): ("standard", True, False),
        }
        scenarios = {scenario.active: scenario for scenario in SCENARIOS["test"]}
        for active, expected_label in expected.items():
            with self.subTest(active=active):
                _, row = build_row("test", scenarios[active], random.Random(15))
                self.assertEqual([message["role"] for message in row["messages"]], ["user", "assistant"])
                label = json.loads(row["messages"][-1]["content"])
                self.assertEqual(tuple(label.values()), expected_label)

    def test_splits_reproduce_from_seed_and_have_distinct_dialogues(self):
        splits = {name: build_split(name, 64, 123) for name in SCENARIOS}
        self.assertEqual(list(splits["train"].items()), list(build_split("train", 64, 123).items()))
        self.assertNotEqual(list(splits["train"].items()), list(build_split("train", 64, 124).items()))
        self.assertEqual([len(rows) for rows in splits.values()], [64, 64, 64])
        self.assertLess(verify_splits(splits), 0.70)

    def test_split_check_rejects_transcript_overlap(self):
        transcript = "Could you check whether the ticket for the order in our chat this morning is still open today?"
        with self.assertRaisesRegex(ValueError, "Exact transcript overlap"):
            verify_splits({"train": {transcript: {}}, "test": {transcript: {}}})
        with self.assertRaisesRegex(ValueError, "Near-duplicate transcripts"):
            verify_splits({"train": {transcript: {}}, "test": {transcript.replace("today", "tomorrow"): {}}})
