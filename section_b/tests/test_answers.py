"""answers.md numbers are re-derived by scripts/verify_answers.py (CPU)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import verify_answers as va  # noqa: E402


def test_q1_parameter_counts():
    r = va.q1()
    assert r["ok"] and r["per_layer"] == 622_592 and r["total"] == r["peft_total"] == 17_432_576


def test_q2_scaling():
    r = va.q2()
    assert r["ok"] and (r["alpha_over_r"], r["alpha_over_sqrt_r"]) == (2, 8)


def test_q3_variance_and_saturation():
    r = va.q3(n=50_000)
    assert r["ok"] and abs(r["exact_std"] - 11.3137) < 1e-4


def test_q4_init_gradients_and_merge():
    r = va.q4()
    assert r["ok"] and r["grad_A_initial_max"] == 0.0 and r["grad_B_initial_max"] > 0


def test_answers_md_states_the_verified_numbers():
    t = (ROOT / "answers.md").read_text(encoding="utf-8")
    for s in ("65,536", "49,152", "131,072", "622,592", "17,432,576", "√128", "11.31", "**2**", "**8**", "merge_and_unload"):
        assert s in t
