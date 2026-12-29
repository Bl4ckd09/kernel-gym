"""Correctness checking, benchmarking, empirical roofline, and grading."""

from __future__ import annotations

import json
import math
from functools import lru_cache
import statistics
from dataclasses import dataclass, asdict

import torch

from .registry import Challenge


def _dev() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit(
            "kernel-gym needs a CUDA GPU (Triton has no macOS backend). "
            "Sync this repo to a GPU box and rerun."
        )
    return torch.device("cuda")


# ---------------------------------------------------------------- correctness

@dataclass
class CheckResult:
    challenge: str
    preset: str
    dtype: str
    passed: bool
    max_abs_err: float
    max_rel_err: float
    detail: str = ""


def _as_tensors(x):
    """Normalize a challenge output (Tensor | scalar | tuple/list) to a list of tensors."""
    if isinstance(x, (tuple, list)):
        return list(x)
    if isinstance(x, torch.Tensor):
        return [x]
    return [torch.as_tensor(x)]


def check(ch: Challenge, preset: str, dtype: torch.dtype) -> CheckResult:
    device = _dev()
    torch.manual_seed(0)
    inputs = ch.make_inputs(preset, device, dtype)
    refs = _as_tensors(ch.reference(**inputs))
    outs = _as_tensors(ch.solution(**inputs))
    if len(outs) != len(refs):
        return CheckResult(ch.id, preset, str(dtype), False, float("inf"), float("inf"),
                           f"returned {len(outs)} tensors, expected {len(refs)}")
    rtol, atol = ch.tol[dtype]
    max_abs, max_rel, ok = 0.0, 0.0, True
    for i, (out, ref) in enumerate(zip(outs, refs)):
        if out.dtype != ref.dtype:
            return CheckResult(ch.id, preset, str(dtype), False, float("inf"), float("inf"),
                               f"out[{i}] dtype {out.dtype} != {ref.dtype}")
        if out.shape != ref.shape:
            return CheckResult(ch.id, preset, str(dtype), False, float("inf"), float("inf"),
                               f"out[{i}] shape {tuple(out.shape)} != {tuple(ref.shape)}")
        ref32, out32 = ref.float(), out.float()
        abs_err = (out32 - ref32).abs()
        max_abs = max(max_abs, abs_err.max().item())
        max_rel = max(max_rel, (abs_err / ref32.abs().clamp_min(1e-6)).max().item())
        ok = ok and bool(torch.all(abs_err <= atol + rtol * ref32.abs()))
    return CheckResult(ch.id, preset, str(dtype), ok, max_abs, max_rel)


# ---------------------------------------------------------------- benchmarking

@dataclass
class BenchResult:
    challenge: str
    preset: str
    dtype: str
    triton_ms: float | None
    baseline_ms: float | None
    speedup: float
    achieved_gbps: float
    achieved_tflops: float  # legacy field name, TOPS for integer kernels
    pct_roof: float          # achieved vs roofline ceiling for this AI
    arithmetic_intensity: float
    grade: str
    detail: str = ""
    baseline_name: str = ""
    compute_dtype: str = ""
    peak_gbps: float = 0.
    peak_tops: float = 0.
    gpu: str = ""
    methodology: str = "native-median-v2"


def _bench_fn(fn, **inputs) -> float:
    from triton.testing import do_bench
    ms = do_bench(lambda: fn(**inputs), warmup=25, rep=100, return_mode="median")
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError(f"invalid median timing: {ms}")
    return ms


def _peak_matmul(device, dtype, size):
    if dtype == torch.int8:
        # Match the tensor core operation, including int32 accumulation.
        a = torch.randint(-127, 128, (size, size), device=device, dtype=dtype)
        b = torch.randint(-127, 128, (size, size), device=device, dtype=dtype).T
        return lambda: torch._int_mm(a, b)
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn_like(a)
    return lambda: a @ b


@lru_cache(maxsize=None)
def _calibrate(device, dtype):
    with torch.cuda.device(device):
        x = torch.empty(1 << 28, device=device, dtype=torch.float16)
        y = torch.empty_like(x)
        bw = 2 * x.nbytes / _bench_fn(lambda: y.copy_(x)) / 1e6
        del x, y
        size = 8192
        ms = _bench_fn(_peak_matmul(device, dtype, size))
        return bw, 2 * size**3 / ms / 1e9


def measured_peaks(device, dtype):
    """Empirical GB/s and TOPS. Never substitute fp16 for an unavailable int8 probe."""
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _calibrate(device, dtype)


def bench(ch: Challenge, preset: str, dtype: torch.dtype) -> BenchResult:
    return bench_many(ch, preset, (dtype,))[0]


def bench_many(ch: Challenge, preset: str, dtypes) -> list[BenchResult]:
    """Timing filters never narrow the correctness matrix."""
    def failed(dtype, detail):
        return BenchResult(ch.id, preset, str(dtype), None, None, 0., 0., 0., 0., 0., "F", detail)

    if not ch.presets or not ch.dtypes or not dtypes:
        raise ValueError(f"{ch.id}: empty correctness or timing matrix")
    if preset not in ch.presets or any(dt not in ch.dtypes for dt in dtypes):
        raise ValueError(f"{ch.id}: undeclared timing preset or dtype")

    for case in ch.presets:
        for dt in ch.dtypes:
            try:
                result = check(ch, case, dt)
                if result.passed:
                    continue
                reason = result.detail or f"max_abs={result.max_abs_err:.2e}"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            return [failed(dtype, f"{case} {dt}: {reason}") for dtype in dtypes]

    rows = []
    for dtype in dtypes:
        try:
            rows.append(_time_case(ch, preset, dtype))
        except Exception as exc:
            rows.append(failed(dtype, f"{type(exc).__name__}: {exc}"))
    return rows


def _time_case(ch: Challenge, preset: str, dtype: torch.dtype) -> BenchResult:
    device = _dev()
    torch.manual_seed(0)
    inputs = ch.make_inputs(preset, device, dtype)
    t_ms = _bench_fn(ch.solution, **inputs)
    b_ms = _bench_fn(ch.timed_baseline(inputs))
    speedup = b_ms / t_ms

    fl, by = ch.flops(inputs), ch.bytes(inputs)
    gbps = by / (t_ms * 1e-3) / 1e9
    tflops = fl / (t_ms * 1e-3) / 1e12
    ai = fl / max(by, 1.0)
    compute = ch.compute_dtype or dtype
    peak_bw, peak_fl = measured_peaks(device, compute)
    roof_tflops = min(peak_fl, ai * peak_bw / 1e3)  # GB/s * flop/byte -> GFLOPS -> TFLOPS
    pct = (tflops / roof_tflops * 100) if roof_tflops > 0 else 0.0

    grade = "C"
    if speedup >= ch.grade_b:
        grade = "B"
    if speedup >= ch.grade_a:
        grade = "A"
    return BenchResult(ch.id, preset, str(dtype), t_ms, b_ms, speedup,
                       gbps, tflops, pct, ai, grade,
                       baseline_name=(ch.prepare_baseline or ch.baseline).__name__,
                       compute_dtype=str(compute), peak_gbps=peak_bw, peak_tops=peak_fl,
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")


# ---------------------------------------------------------------- report card

def report(results: list[BenchResult], path: str | None = None) -> str:
    from tabulate import tabulate

    def timing(ms):
        return "-" if ms is None else f"{ms:.3f}"

    rows = [[r.challenge, r.preset, r.dtype.replace("torch.", ""),
             timing(r.triton_ms), timing(r.baseline_ms), f"{r.speedup:.2f}x",
             f"{r.achieved_gbps:.0f}", f"{r.achieved_tflops:.1f}",
             f"{r.pct_roof:.0f}%", r.grade] for r in results]
    table = tabulate(rows, headers=["id", "preset", "dtype", "triton ms", "base ms",
                                    "speedup", "GB/s", "TOPS", "%roof", "grade"])
    grades = [r.grade for r in results]
    gpa = statistics.mean({"F": 0, "C": 2, "B": 3, "A": 4}[g] for g in grades) if grades else 0
    summary = f"\n{len(grades)} runs — A:{grades.count('A')} B:{grades.count('B')} " \
              f"C:{grades.count('C')} F:{grades.count('F')} — GPA {gpa:.2f}"
    if path:
        with open(path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2, allow_nan=False)
    return table + summary
