import csv

import pytest
from palimpsest.protocol.splits import SCENES
from scripts.verify_all_results import RESULTS, integrity, summaries


def rows(file):
    with (RESULTS / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_frozen_supplement():
    assert integrity() == 105
    assert sum(summaries(RESULTS).values()) == 1036


@pytest.mark.parametrize(
    "name,file",
    [
        ("development", "T66_scene_seed_metrics.csv"),
        ("confirmation", "T14_scene_seed_metrics.csv"),
        ("s1", "T24_S1_scene_seed_metrics.csv"),
    ],
)
def test_released_scene_keys(name, file):
    assert set(SCENES[name]) == {r["scene"] for r in rows(file)}


def test_confirmation_decisions():
    pairs = {
        (r["method"] + "-" + r["reference"], r["metric"], r["stage"]): r
        for r in rows("T14_pairs.csv")
    }
    gates = rows("T14_criteria.csv")
    assert len(gates) == 5
    for gate in gates:
        ref = pairs[gate["comparison"], gate["metric"], gate["stage"]]
        assert ref["valid_scenes"] == gate["valid_scenes"]
        for a, b in (
            ("point_pp", "difference_pp"),
            ("ci_low", "ci_low"),
            ("ci_high", "ci_high"),
        ):
            assert float(gate[a]) == pytest.approx(float(ref[b]), abs=1e-10)
    assert {g["passed"] for g in gates} == {"True"}


def test_joint_counts():
    a = rows("joint_confirmation.csv")
    assert len(a) == 99
    assert (
        sum(float(r["ret_vs_redenoise"]) > 0 and float(r["chg_vs_hold"]) > 0 for r in a)
        == 88
    )
