"""Exercise Cedar label projection and policy-family holdout boundaries."""

import json
import tempfile
import unittest
from pathlib import Path

from data import Fixture, parse_fixture, reserve_holdout, write_splits


class PolicyDecisionsDataTests(unittest.TestCase):
    def test_parse_projects_only_supplied_requests_with_error_free_labels(self):
        prompts = [
            {"request": request_id, "action": {}, "principal": {}, "resource": {}, "context": {"n": number}}
            for number, request_id in enumerate(("R1", "R2"), 1)
        ]
        requests = "\n".join(json.dumps(prompt) for prompt in prompts)
        instruction = (
            "Original grading instructions\n\npolicy0\npermit(principal, action, resource);\n\n"
            f"Entities\n[]\n\nRequests\n{requests}\n\nOriginal output path instruction"
        )
        oracle = {
            "results": [
                {"request": "R2", "decision": "deny", "determining": [], "errors": ["policy0"]},
                {"request": "R1", "decision": "allow", "determining": ["policy0"], "errors": []},
            ],
        }

        fixture = parse_fixture("case-a", ["a" * 40], instruction, oracle)

        self.assertEqual(fixture.error_requests, 1)
        self.assertEqual(len(fixture.examples), 1)
        prompt, decision = fixture.examples[0]
        self.assertEqual(decision, "allow")
        self.assertEqual(
            json.loads(prompt.split("\nRequest\n", 1)[1]), {k: v for k, v in prompts[0].items() if k != "request"}
        )
        self.assertNotIn("Original", prompt)
        self.assertNotIn("policy0", prompt)

    def test_holdout_discards_bridging_training_cases(self):
        test = Fixture("test", frozenset({"p1", "p2"}), ())
        bridge = Fixture("bridge", frozenset({"p2", "p3"}), ())
        train = Fixture("train", frozenset({"p3", "p4"}), ())

        self.assertEqual(reserve_holdout([test], [bridge, train], count=1, seed=7), ([test], [train]))

    def test_writing_rejects_cross_split_policy_overlap(self):
        rows = (("prompt a", "allow"), ("prompt b", "deny"))
        train = Fixture("train", frozenset({"p1"}), rows)
        test = Fixture("test", frozenset({"p1"}), rows)

        with tempfile.TemporaryDirectory() as out:
            output_dir = Path(out)
            with self.assertRaisesRegex(ValueError, "overlaps the test split"):
                write_splits(output_dir, {"train": [train], "test": [test]})
            self.assertEqual(list(output_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
