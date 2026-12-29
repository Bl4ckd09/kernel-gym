"""Run each regression in a separate copy. Only the expected assertion counts."""
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Source, unique anchor, replacement, exact pytest case.
MUTATIONS = [
    ("challenges/t4_cross_entropy.py", 'F.cross_entropy(logits, target',
     'F.cross_entropy(logits.float(), target', 'test_ce_native'),
    ("challenges/t4_layernorm_backward.py", 'prepare_baseline=prepare_layernorm_backward,',
     '', 'test_backward_only[t4.02-layer_norm]'),
    ("challenges/t5_flash_attention_bwd.py", 'prepare_baseline=prepare_sdpa_backward,',
     '', 'test_backward_only[t5.02-scaled_dot_product_attention]'),
    ("challenges/t3_int8_matmul.py", 'return lambda: a @ b',
     'return lambda: (xq.float() * xs[:, None]).half() @ (wq.float() * ws[None, :]).half()',
     'test_int8_prepared'),
    ("gym/harness.py", 'measured_peaks(device, compute)',
     'measured_peaks(device, torch.float16)', 'test_int8_roof_and_timing'),
    ("gym/harness.py", 'return_mode="median"', 'return_mode="mean"', 'test_median'),
]


def run(source, old, new, test):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for package in ("gym", "challenges"):
            shutil.copytree(ROOT / package, root / package, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "tests/test_methodology.py", root / "test_methodology.py")
        path = root / source
        text = path.read_text()
        if text.count(old) != 1:
            raise RuntimeError(f"{source}: stale mutation for {test}")
        path.write_text(text.replace(old, new))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "--junitxml=result.xml",
             f"test_methodology.py::{test}"], cwd=root, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        if result.returncode == 1:
            cases = ET.parse(root / "result.xml").findall(".//testcase")
            if len(cases) == 1 and cases[0].get("name") == test:
                failure = cases[0].find("failure")
                if failure is not None and "AssertionError" in (failure.text or ""):
                    print(f"Caught {test}")
                    return
        raise RuntimeError(f"Mutation survived or failed unexpectedly: {test}\n{result.stdout}")


if __name__ == "__main__":
    for mutation in MUTATIONS:
        run(*mutation)
