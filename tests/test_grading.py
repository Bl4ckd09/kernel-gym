"""Exercise the real grading decisions with CPU tensors and fixed timing."""
import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import torch

from gym import Challenge, harness
from gym import __main__ as cli


@pytest.fixture
def challenge(monkeypatch):
    monkeypatch.setattr(harness, "_dev", lambda: torch.device("cpu"))
    monkeypatch.setattr(harness, "measured_peaks", lambda device, dtype: (100, 10))
    return Challenge(
        id="toy", name="identity", tier=1, description="", sources=[],
        presets={"small": {}, "odd": {}, "bench": {}},
        make_inputs=lambda preset, device, dtype: dict(
            x=torch.ones({"small": 1, "odd": 3, "bench": 4}[preset], dtype=dtype)),
        reference=lambda x: x.clone(), solution=lambda x: x,
        flops=lambda inputs: 4, bytes=lambda inputs: 16,
    )


def test_wrong_auxiliary_dtype(challenge):
    challenge.reference = lambda x: (x, x.float())
    challenge.solution = lambda x: (x, x.half())
    result = harness.check(challenge, "bench", torch.float16)
    assert not result.passed and "out[1]" in result.detail and "dtype" in result.detail


@pytest.mark.parametrize("bad", ["small", "other_dtype", "crash"])
def test_grade_gate_includes_all_cases(challenge, monkeypatch, bad):
    def solve(x):
        if bad == "crash" and len(x) == 3:
            raise RuntimeError("invalid odd shape")
        if (bad == "small" and len(x) == 1) or (bad == "other_dtype" and x.dtype == torch.float16):
            return x + 1
        return x

    challenge.solution = solve
    timing = MagicMock(return_value=1.)
    monkeypatch.setattr(harness, "_bench_fn", timing)
    result = harness.bench(challenge, "bench", torch.float32)
    assert result.grade == "F"
    timing.assert_not_called()


def test_cli_filtered_failure(challenge, tmp_path, monkeypatch):
    challenge.solution = lambda x: x if len(x) == 4 else x + 1
    monkeypatch.setattr(cli.registry, "load_all", lambda: {"toy": challenge})
    monkeypatch.setattr(harness, "_bench_fn", lambda *a, **kw: 1.)
    path = tmp_path / "card.json"
    monkeypatch.setattr(sys, "argv", ["gym", "grade", "toy", "--preset", "bench",
                                      "--dtype", "fp32", "--json", str(path)])
    assert cli.main() == 1
    row, = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert row["grade"] == "F" and row["triton_ms"] is None


def test_success_checks_each_case_once(challenge, monkeypatch):
    cases = []
    challenge.solution = lambda x: cases.append((len(x), x.dtype)) or x
    monkeypatch.setattr(harness, "_bench_fn", lambda *a, **kw: 1.)
    rows = harness.bench_many(challenge, "bench", challenge.dtypes)
    assert [r.grade for r in rows] == ["A", "A"]
    assert sorted(map(str, cases)) == sorted(str((n, dt)) for n in (1, 3, 4) for dt in challenge.dtypes)


@pytest.fixture
def runner(monkeypatch):
    # Import the launcher without installing the Modal client on CPU CI.
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    import runpy
    from types import SimpleNamespace
    return SimpleNamespace(**runpy.run_module("modal_run"))


@pytest.mark.parametrize("failure", ["pytest", "test", "grade"])
def test_runner_stops_on_failed_command(runner, monkeypatch, failure):
    calls = []

    def run(argv, *, cwd, check):
        assert check
        calls.append(argv)
        if failure in argv:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_checks("all", "")
    assert failure in calls[-1]


def test_runner_requires_fresh_grade_card(runner, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    assert runner.run_checks("test", "") is None
    with pytest.raises(FileNotFoundError):
        runner.run_checks("grade", "")
    with pytest.raises(ValueError):
        runner.run_checks("typo", "")

def test_runner_returns_only_current_card(runner, monkeypatch):
    from pathlib import Path

    calls = []

    def run(argv, *, cwd, check):
        calls.append(argv)
        assert check and argv[-2:] == ["--solutions", "attempts/two words"]
        if "grade" in argv:
            Path(argv[argv.index("--json") + 1]).write_text("fresh")

    monkeypatch.setattr(subprocess, "run", run)
    assert runner.run_checks("grade", "attempts/two words") == "fresh"
    assert len(calls) == 1
