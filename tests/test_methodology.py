"""Exercise the functions handed to the timer without a CUDA device."""
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gym import harness, registry


@pytest.mark.parametrize("cid,op", [("t4.02", "layer_norm"), ("t5.02", "scaled_dot_product_attention")])
def test_backward_only(cid, op, monkeypatch):
    ch = registry.get(cid)
    inputs = ch.make_inputs("small", "cpu", torch.bfloat16)
    if cid == "t4.02":
        inputs["dy"].mul_(0.05)  # Bound the bfloat16 column sums on CPU.
    expected = ch.reference(**inputs)
    calls = []
    original = getattr(F, op)

    def forward(x, *a, **kw):
        calls.append(x.dtype)
        return original(x, *a, **kw)

    monkeypatch.setattr(F, op, forward)
    timed = ch.timed_baseline(inputs)
    assert calls == [torch.bfloat16]
    for _ in range(2):
        actual = timed()
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0.1, rtol=0.1)
    assert calls == [torch.bfloat16]


def test_ce_native(monkeypatch):
    ch = registry.get("t4.01")
    inputs = ch.make_inputs("small", "cpu", torch.bfloat16)
    expected = ch.reference(**inputs)
    original = F.cross_entropy

    def ce(x, *args, **kwargs):
        assert x.dtype == torch.bfloat16
        return original(x, *args, **kwargs)

    monkeypatch.setattr(F, "cross_entropy", ce)
    torch.testing.assert_close(ch.baseline(**inputs), expected, atol=.05, rtol=.01)


def test_int8_prepared():
    ch = registry.get("t3.02")
    inputs = ch.make_inputs("odd", "cpu", torch.float16)
    timed = ch.timed_baseline(inputs)
    x = (inputs["xq"].float() * inputs["xs"][:, None]).half()
    w = (inputs["wq"].float() * inputs["ws"][None, :]).half()
    for t in inputs.values():
        t.zero_()
    torch.testing.assert_close(timed(), x @ w)


def test_median(monkeypatch):
    calls = []
    def timer(fn, **kw):
        calls.append(kw)
        return fn()
    monkeypatch.setitem(sys.modules, "triton.testing", SimpleNamespace(do_bench=timer))
    assert harness._bench_fn(lambda: 1.) == 1.
    assert calls == [dict(warmup=25, rep=100, return_mode="median")]


def test_int8_probe(monkeypatch):
    calls = []
    def mm(a, b):
        calls.append((a.dtype, b.dtype))
        return a.int() @ b.int()
    monkeypatch.setattr(torch, "_int_mm", mm, raising=False)
    assert harness._peak_matmul("cpu", torch.int8, 16)().dtype == torch.int32
    assert calls == [(torch.int8, torch.int8)]


def test_int8_roof_and_timing(monkeypatch):
    ch = registry.get("t3.02")
    monkeypatch.setattr(harness, "_dev", lambda: torch.device("cpu"))
    monkeypatch.setattr(ch, "solution", ch.reference)
    calls = []
    def time(fn, **inputs):
        calls.append((fn, inputs))
        return len(calls) * .1

    monkeypatch.setattr(harness, "_bench_fn", time)
    monkeypatch.setattr(harness, "measured_peaks",
                        lambda device, dt: (1000., 2. if dt == torch.int8 else 1.))
    row = harness._time_case(ch, "odd", torch.float16)
    assert row.compute_dtype == "torch.int8" and row.peak_tops == 2.
    assert row.pct_roof == pytest.approx(100 * row.achieved_tflops / 2.)
    assert row.speedup == 2.
    assert calls[1][1] == {}
    assert calls[1][0]().dtype == torch.float16


def test_calibration_key(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(harness, "_calibrate", lambda device, dtype: (device.index, dtype))
    assert harness.measured_peaks(torch.device("cuda"), torch.float16) == (2, torch.float16)
    assert harness.measured_peaks(torch.device("cuda:1"), torch.bfloat16) == (1, torch.bfloat16)


def test_historical_results():
    from scripts.historical_cards import ROOT, check
    text = (ROOT / "README.md").read_text()
    check(text)
    with pytest.raises(ValueError):
        check(text.replace("| 30 | 27 |", "| 30 | 30 |"))
    with pytest.raises(ValueError):
        check(text + "\n## Results\n")


def test_no_fp16_fallback(monkeypatch):
    def unsupported(*args):
        raise RuntimeError("no int8 probe")
    monkeypatch.setattr(torch, "_int_mm", unsupported, raising=False)
    with pytest.raises(RuntimeError, match="no int8 probe"):
        harness._peak_matmul("cpu", torch.int8, 16)()


def test_delta_charged_to_backward(monkeypatch):
    from challenges import t5_flash_attention_bwd as mod
    calls = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((self.name, args))

    monkeypatch.setattr(mod, "require_triton", lambda: None)
    for name in ("_bwd_preprocess", "_bwd_dkdv", "_bwd_dq"):
        monkeypatch.setattr(mod, name, Kernel(name))
    inputs = mod.make_inputs("small", "cpu", torch.float32)
    mod.solution(**inputs)
    assert [name for name, args in calls] == ["_bwd_preprocess", "_bwd_dkdv", "_bwd_dq"]
    delta = calls[0][1][2]
    assert delta is not inputs["delta"]
    assert delta is calls[1][1][5] is calls[2][1][5]


@pytest.mark.parametrize("cid", ["t2.02", "t2.03"])
def test_native_forward(cid):
    ch = registry.get(cid)
    inputs = ch.make_inputs("small", "cpu", torch.float16)
    if cid == "t2.02" and not hasattr(F, "rms_norm"):
        pytest.skip("torch below the project minimum")
    torch.testing.assert_close(ch.timed_baseline(inputs)(), ch.reference(**inputs),
                               atol=.01, rtol=.01)
