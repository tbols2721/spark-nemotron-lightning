"""CPU-only unit tests for the manual GPU preflight; mock all system calls."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from sm121_fp4_verify import BusyDevice, exact_float, ready_device


class PreflightTests(TestCase):
    def test_allows_background_display_only(self):
        with patch("sm121_fp4_verify.subprocess.run", side_effect=[
            SimpleNamespace(stdout=""), SimpleNamespace(stdout="5, 12.1\n"),
            SimpleNamespace(stdout=""),
        ]) as run:
            ready_device()
            self.assertEqual(run.call_count, 3)

    def test_rejects_busy_unknown_wrong_or_multiple_gpu(self):
        for value in ("6, 12.1", "[N/A], 12.1", "0, 12.0", "0, 12.1\n0, 12.1", ""):
            with self.subTest(value=value), patch("sm121_fp4_verify.subprocess.run", side_effect=[
                SimpleNamespace(stdout=""), SimpleNamespace(stdout=value),
            ]) as run, self.assertRaises(BusyDevice):
                ready_device()
            self.assertEqual(run.call_count, 2)

    def test_rejects_existing_and_new_compute_context(self):
        for output in (["123", "0, 12.1"], ["", "0, 12.1", "123"]):
            with self.subTest(count=len(output)), patch("sm121_fp4_verify.subprocess.run", side_effect=[
                SimpleNamespace(stdout=x) for x in output
            ]), self.assertRaises(BusyDevice):
                ready_device()

    def test_fails_closed_on_status_error(self):
        with patch("sm121_fp4_verify.subprocess.run", side_effect=OSError), self.assertRaises(BusyDevice):
            ready_device()

    def test_binary64_comparison_preserves_signed_zero(self):
        self.assertTrue(exact_float(-0.0, -0.0))
        self.assertFalse(exact_float(0.0, -0.0))
        self.assertFalse(exact_float(float("inf"), float("inf")))
