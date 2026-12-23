"""Run the numerical supplement unchanged in an isolated copy."""

import argparse
import ast
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from os import environ
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent / "results"
CHECKS = (
    "check_anchor",
    "check_evidence",
    "check_pose",
    "check_readings",
    "check_coverage",
    "sensitivity",
    "strategy_contrasts",
    "reproduce",
)


def integrity(root=RESULTS):
    rows = (BASE / "results.sha256").read_text(encoding="utf8").splitlines()
    expected = {line[66:]: line[:64] for line in rows}
    if len(expected) != 105:
        raise ValueError("Expected 105 numerical supplement files")
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")
    return len(expected)


def summaries(root):
    """Check intervals and paired means even for aggregate-only releases."""
    checked = {}
    for stem in (
        "T13b_pairs",
        "T18_pairs",
        "T18_DE_pairs",
        "T22_N3_paired_comparisons",
        "T22c_pred_minus_gt",
    ):
        with (root / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            if "ci95" in r:
                low, high = json.loads(r["ci95"])
                seeds = ast.literal_eval(r["seed_differences"])
            elif "difference_pp" in r:
                low, high = float(r["ci_low"]), float(r["ci_high"])
                seeds = [float(r[f"seed{i}_difference"]) for i in range(3)]
                assert math.isclose(
                    float(r["method_paired_mean"]) - float(r["reference_paired_mean"]),
                    float(r["difference_pp"]),
                    abs_tol=1e-8,
                )
            else:
                low, high = (
                    float(r.get("low", r.get("ci95_low"))),
                    float(r.get("high", r.get("ci95_high"))),
                )
                seeds = [float(r[f"seed{i}"]) for i in range(3)]
            mean = float(r.get("mean", r.get("difference_pp")))
            assert low <= high and len(seeds) == 3
            assert math.isclose(
                sum(x for x in seeds if x is not None)
                / sum(x is not None for x in seeds),
                mean,
                abs_tol=1e-8,
            ), (stem, r)
        checked[stem] = len(rows)
    return checked


def main():
    sys.dont_write_bytecode = True
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New external directory for figures and summaries"
    )
    args = parser.parse_args()
    start = time.monotonic()
    print(f"{integrity()} supplement files verified.", flush=True)
    print(
        "Aggregate checks (no interval reconstruction):", summaries(RESULTS), flush=True
    )
    with tempfile.TemporaryDirectory(prefix="palimpsest-check-") as temp:
        work = Path(temp) / "results"
        work.mkdir()
        for path in RESULTS.iterdir():
            if path.is_file():
                shutil.copyfile(path, work / path.name)
        env = dict(
            environ,
            MPLCONFIGDIR=str(Path(temp) / "plots"),
            PYTHONUTF8="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        env.pop("PYTHONOPTIMIZE", None)
        for check in CHECKS:
            run = subprocess.run(
                [sys.executable, "-B", check + ".py"], cwd=work, env=env
            )
            print(f"{check}.py exit={run.returncode}", flush=True)
            run.check_returncode()
        import pandas as pd

        if __package__:
            from .tables import check
        else:
            from tables import check
        outputs = work / "reproduced"
        check(outputs)
        for path in RESULTS.glob("joint_*.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                pd.read_csv(outputs / path.name),
                check_exact=False,
                rtol=1e-10,
                atol=1e-10,
            )
        for fig in ("Fig7", "Fig9"):
            for ext, header in (("pdf", b"%PDF"), ("png", b"\x89PNG")):
                assert (outputs / f"{fig}.{ext}").read_bytes().startswith(header)
        if args.output:
            dest = args.output.resolve()
            if dest.is_relative_to(BASE.parent):
                raise ValueError("Choose a new directory outside this checkout")
            dest.mkdir(parents=True, exist_ok=False)
        else:
            dest = Path(tempfile.mkdtemp(prefix="palimpsest-figures-"))
        shutil.copytree(outputs, dest, dirs_exist_ok=True)
    print(f"Verified in {time.monotonic() - start:.2f} s. Figures and checks: {dest}")


if __name__ == "__main__":
    main()
