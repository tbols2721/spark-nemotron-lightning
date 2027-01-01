import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-B", "-m", "spark_nemotron_lightning", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)


class CLITests(unittest.TestCase):
    def test_actual_subcommands_json(self):
        for args, kind in (
            (["memory-plan", "--context", "32768", "--weights", "nvfp4-ideal"], "synthetic-memory-estimate"),
            (["fp4-demo"], "synthetic-cpu-fp4-reference"),
            (["benchmark-plan", "--lengths", "256", "4096"], "benchmark-plan-only"),
        ):
            with self.subTest(args=args):
                response = run(*args)
                self.assertEqual(response.returncode, 0, response.stderr)
                self.assertEqual(response.stderr, "")
                self.assertEqual(json.loads(response.stdout)["kind"], kind)

    def test_invalid_inputs_never_emit_measurement(self):
        for args in (["memory-plan", "--context", "262145"],
                     ["memory-plan", "--context", "9"*100],
                     ["memory-plan", "--weights", "../model"],
                     ["memory-plan", "--sequences", "-1"],
                     ["benchmark-plan", "--lengths", "262144"],
                     ["fp4-demo", "--path", "/never/read"],
                     ["serve"]):
            result = run(*args)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_help_declares_cpu_only(self):
        response = run("--help")
        self.assertEqual(response.returncode, 0)
        self.assertIn("CPU-only", response.stdout)
