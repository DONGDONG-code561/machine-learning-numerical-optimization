"""End-to-end report generation on a small real dataset."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CommandLineTests(unittest.TestCase):
    def test_classification_report_and_disjoint_split(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "MPLCONFIGDIR": str(Path(tmp) / "mpl")}
            result = subprocess.run([
                sys.executable, str(root / "run_experiments.py"),
                "--experiment", "classification", "--seed", "42", "--output", tmp,
            ], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = Path(tmp)
            data = json.loads((output / "metrics.json").read_text())["experiments"]["classification"]
            train, test = set(data["train_indices"]), set(data["test_indices"])
            self.assertFalse(train & test)
            self.assertEqual(len(train | test), 150)
            self.assertEqual(data["test_size"], 38)
            self.assertTrue((output / "report.md").is_file())
            for name in data["figures"]:
                self.assertGreater((output / "classification" / name).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
