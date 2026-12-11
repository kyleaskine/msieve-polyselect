import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from score_pools import BUDGET_FILE, JOURNAL, check_prefix_budgets


class PrefixBudgetTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directories = [Path(temporary.name) / alpha for alpha in ("0.50", "0.25")]
        for directory in self.directories:
            (directory / JOURNAL).parent.mkdir(parents=True)
            (directory / JOURNAL).write_bytes(directory.name.encode())
            self.record_budget(directory, 20)

    def record_budget(self, directory, seconds):
        (directory / BUDGET_FILE).write_text(json.dumps({
            "budget_seconds": seconds,
            "journal_sha256": sha256((directory / JOURNAL).read_bytes()).hexdigest(),
        }))

    def test_omitted_or_matching_budget(self):
        check_prefix_budgets(self.directories, None)
        check_prefix_budgets(self.directories, 20)

    def test_explicit_budget_mismatch(self):
        with self.assertRaisesRegex(ValueError, "captured with 20 seconds, requested 5 seconds"):
            check_prefix_budgets(self.directories, 5)

    def test_unequal_saved_budgets(self):
        self.record_budget(self.directories[1], 15)
        with self.assertRaisesRegex(ValueError, "different capture budgets"):
            check_prefix_budgets(self.directories, None)

    def test_checkpoint_changed(self):
        (self.directories[1] / JOURNAL).write_bytes(b"another capture")
        with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
            check_prefix_budgets(self.directories, 20)


if __name__ == "__main__":
    unittest.main()
