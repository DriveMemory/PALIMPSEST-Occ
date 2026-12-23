"""Rebuild the paper's numeric table bodies in reading order, omitting dashes."""

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent / "results"
STAGES = ("pre_patch", "redecoded")
RET, CHG, FF, FO, SEM = (
    "retained_iou",
    "changed_iou",
    "stale_false_free",
    "stale_false_occupied",
    "changed_miou",
)
CURRENT = (RET, CHG, FF, FO, SEM)
FUTURE = [f"future_{kind}_{h}" for kind in ("all", "dynamic") for h in (1, 2, 3)]
PAL, RAW, RED, HOLD = "HYB2", "PAL_raw", "M1_post", "NG_hold_cv"


@lru_cache(None)
def read(stem):
    with (RESULTS / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def one(stem, **keys):
    hits = [r for r in read(stem) if all(r[k] == str(v) for k, v in keys.items())]
    if len(hits) != 1:
        raise ValueError((stem, keys, len(hits)))
    return hits[0]


def estimate(r):
    mean = next(
        float(r[k]) for k in ("mean", "mean_percent", "difference_pp") if k in r
    )
    if "ci95" in r:
        return [mean, *json.loads(r["ci95"])]
    for low, high in [
        ("low", "high"),
        ("lo", "hi"),
        ("ci_low", "ci_high"),
        ("CI_low", "CI_high"),
        ("ci95_low", "ci95_high"),
        ("ci_low_pp", "ci_high_pp"),
    ]:
        if low in r:
            return [mean, float(r[low]), float(r[high])]
    raise KeyError(r)


def flatten(groups):
    return [v for group in groups for v in group]


def main_tables():
    result = {"I": [], "II": [], "III": [], "S8": [], "S9": []}
    for method in (
        "C1",
        "C3",
        "NG_hold",
        HOLD,
        "C1_post",
        RED,
        "HoldCV_clear",
        "LogOdds_age_cv",
        "PAL_no_add",
        "PAL_rule_clear",
        "A1",
        PAL,
        RAW,
    ):
        compact, full = [], []
        for split in ("dev", "confirm"):
            if split == "confirm" and method not in (
                "C1",
                "C3",
                "NG_hold",
                HOLD,
                "C1_post",
                RED,
                PAL,
            ):
                continue
            for metric in CURRENT:
                if split == "dev" and method == "NG_hold" and metric == SEM:
                    continue
                if split == "dev" and (
                    method == "A1" or method == "C1_post" and metric == SEM
                ):
                    r = one(
                        "T66_summary_metrics",
                        method=method,
                        metric="redecoded_" + metric,
                    )
                else:
                    stem = "T18_abs"
                    if method in ("NG_hold", "C1_post"):
                        stem = "T13b_abs"
                    if method == "LogOdds_age_cv":
                        stem = "T18_DE_abs"
                    if method == RAW:
                        stem = "T22_N3_absolute_metrics"
                    if split == "confirm":
                        stem = "T14_abs"
                    r = one(
                        stem, configuration=method, stage="redecoded", metric=metric
                    )
                mean, lo, hi = estimate(r)
                compact.extend([mean, (hi - lo) / 2])
                full.extend([mean, lo, hi])
            time = float(
                one("timing_sources", split=split, method_id=method)["median_seconds"]
            )
            compact.append(time)
            full.append(time)
        result["I"].append(compact)
        result["S8"].append(full)
    for condition in ("come", "light", "heavy", "gt", "pred"):
        for method in (RED, HOLD, PAL):
            stem = "T16_abs"
            keys = dict(configuration=method, stage="redecoded")
            if condition in ("light", "heavy"):
                stem = "T18_DE_abs"
                keys.update(configuration=f"D_{method}_{condition}")
            elif condition in ("gt", "pred"):
                stem = "T22c_absolute_metrics"
                keys.update(group=condition)
            result["II"].append(
                flatten(estimate(one(stem, metric=m, **keys)) for m in (RET, CHG, FO))
            )
    for domain in ("current_changed50", "current_hidden"):
        for method in (RED, "C3", HOLD, PAL, None):
            row = []
            for metric in ("occupancy_iou", "dynamic_miou"):
                block = []
                for h in (1, 2, 3):
                    keys = dict(domain=domain, metric=metric, horizon_s=h)
                    r = (
                        one("regional_future_absolute_v5", configuration=method, **keys)
                        if method
                        else one("T18_F_pairs", comparison="HYB2-M1_post", **keys)
                    )
                    block.extend(estimate(r))
                if not method:
                    result["III"].append(block)
                row.extend(block)
            result["S9"].append(row)
    return result


def controls(t):
    t["S1"] = [
        [
            float(x)
            for k in ("cell_2", "cell_3", "cell_4")
            for x in re.findall(r"[+-]?\d+\.\d+", r[k])
        ]
        for r in read("supp_table4_diagnostics_both_stages")[1:]
    ]
    t["S2"] = [
        flatten(
            estimate(
                one(
                    "T22c_absolute_metrics",
                    configuration=method,
                    stage=stage,
                    metric=m,
                    group=g,
                )
            )
            for m in CURRENT
        )
        for g in ("gt", "pred")
        for stage in STAGES
        for method in ("C3", RED, HOLD, "HoldCV_clear", PAL, RAW)
    ]
    t["S3"] = [
        flatten(
            estimate(one("strength_scan_existing", stage=stage, strength=s, metric=m))
            for m in (RET, CHG)
        )
        for stage in STAGES
        for s in (0.1, 0.2)
    ]
    ab = "T24_S1_absolute_metrics"
    pair = "T24_S1_paired_comparisons"
    methods = (PAL, RAW, RED, HOLD, "C3")
    t["S4"] = [
        flatten(
            estimate(one(pair, stage=st, comparison=a + "-" + b, metric=m))
            for m in (RET, CHG, FO)
        )
        for st in STAGES
        for a, b in ((RAW, PAL), (PAL, RED), (PAL, HOLD), (RAW, RED), (PAL, "C3"))
    ]
    t["S5"] = [
        flatten(estimate(one(ab, stage=st, configuration=c, metric=m)) for m in CURRENT)
        for st in STAGES
        for c in methods
    ]
    t["S6"] = [
        flatten(
            estimate(one(ab, stage="redecoded", configuration=c, metric=m))
            for m in FUTURE
        )
        for c in methods
    ]
    t["S7"] = [
        flatten(
            estimate(one(pair, stage="redecoded", comparison=a + "-" + b, metric=m))
            for m in [SEM, *FUTURE[:3]]
        )
        for a, b in ((PAL, RED), (RAW, RED), (RAW, PAL))
    ]
    for st, abs_key, pair_key in zip(STAGES, ("S10", "S12"), ("S11", "S13")):
        t[abs_key], t[pair_key] = [], []
        for m in [RET, CHG, FO, FF, SEM, "hidden_total_iou", *FUTURE]:
            absolute, paired = [], []
            for c in ("PAL_post", "PAL_pre_free", "PAL_pre_pinned"):
                r = one("T34_absolute_metrics", stage=st, metric=m, configuration=c)
                absolute.extend([*estimate(r), int(r["scenes"])])
                if c != "PAL_post":
                    r = one(
                        "T34_paired_comparisons",
                        stage=st,
                        metric=m,
                        comparison="PAL_post-" + c,
                    )
                    paired.extend(
                        [*estimate(r), *[float(r[f"seed{i}"]) for i in range(3)]]
                    )
            t[abs_key].append(absolute)
            t[pair_key].append(paired)


def secondary(t, output):
    routing = json.loads((output / "check_evidence.json").read_text())["routing"]
    t["S14"] = []
    for group in ("T13b", "A1", "T14"):
        for h in ("Free", "Static", "Dynamic"):
            row = []
            for c in ("Free", "Static", "Dynamic"):
                if group == "A1":
                    count = one(
                        "T66_branch_routing_counts",
                        method="A1",
                        group="matrix",
                        item=c + "_" + h,
                    )["count"]
                else:
                    count = routing[group]["by_held_then_revised"][h[0] + c[0]]
                row.append(int(count))
            t["S14"].append(row)
    s = json.loads((output / "sensitivity.json").read_text())
    t["S15"] = []
    for r in [
        s["fig3_pooled"],
        *[s["T24_event_sensitivity"][k] for k in ("all", "partial", "whole")],
    ]:
        d = r["loss_hidden_minus_full_pp"]
        t["S15"].append(
            [
                r["scenes"],
                r["hidden"]["loss_percent"],
                r["full"]["loss_percent"],
                d["mean"],
                *d["ci"],
            ]
        )
    t["S16"] = []
    for k in (0, 1, 2, 5, 10):
        r = s["fig9"]["two_references"][str(k)]
        t["S16"].append([*r["marginal"], r["joint"], r["lower_bound"]])
    t["S17"] = []
    for stage in reversed(STAGES):
        for m in (CHG, RET, SEM, FF, FO, "hidden_total_iou"):
            key = stage + "_" + m
            r = one("T66_paired_vs_hyb2", metric=key)
            means = [
                float(one("T66_summary_metrics", method=c, metric=key)["mean"])
                for c in (PAL, "A1")
            ]
            t["S17"].append(
                [*means, *estimate(r), int(r["win"]), int(r["tie"]), int(r["loss"])]
            )
    t["S18"] = []
    for m in (
        "revision_s",
        "encode_decode_s",
        "tracking_s",
        "prediction_s",
        "total_s",
        "total_minus_prediction_s",
    ):
        t["S18"].append(
            [
                1000 * float(one("T66_timings_summary", group=g, metric=m)[k])
                for g in ("HYB2_all", "A1_all")
                for k in ("median", "p95")
            ]
        )
    t["S19"] = []
    for m in (RET, CHG, SEM, FF, FO):
        values = [
            estimate(one("strategy_contrasts", metric=m, contrast=k))
            for k in (
                "denoising_without_selector",
                "denoising_with_selector",
                "difference_of_increments",
            )
        ]
        t["S19"].append([values[0][0], values[1][0], *values[2]])


def pose(t):
    t["S20"] = []
    fields = ["redecoded_" + m for m in (RET, CHG, SEM, FF, FO)]
    for name in ("O_PAL", "O_ReD", "O_Anchor", "Hold", "PAL", "ReD", "Anchor"):
        t["S20"].append(
            [
                float(one("T67_causal_summary_metrics", method=name, metric=m)["mean"])
                for m in fields
            ]
        )
    for name in ("PAL", "ReD", "Anchor"):
        t["S20"].append(
            [
                float(one("T67_causal_vs_oracle_paired", left=name, metric=m)["mean"])
                for m in fields
            ]
        )
    for name in ("ReD", "Anchor", "Hold"):
        t["S20"].append(
            [
                float(
                    one(
                        "T67_causal_paired_comparisons",
                        left="PAL",
                        right=name,
                        metric=m,
                    )["mean"]
                )
                for m in fields
            ]
        )
    t["S21"] = []
    for c, m in (("ReD", RET), ("Anchor", CHG)):
        r = one("T67_causal_interaction_effects", baseline=c, metric=m)
        t["S21"].append(
            [float(r[p + k]) for p in ("O_", "C_", "") for k in ("mean", "low", "high")]
        )
    for target in ("hidden", "full"):
        for condition in ("Oracle", "Causal", "Causal-Oracle"):
            r = one(
                "T67_causal_washout_summary",
                target=target,
                protocol="pooled",
                condition=condition,
            )
            t["S21"].append(
                [
                    float(r[k])
                    for k in (
                        "G0",
                        "G0_low",
                        "G0_high",
                        "G02",
                        "G02_low",
                        "G02_high",
                        "loss",
                        "low",
                        "high",
                    )
                ]
            )

    def future(c, h, m, kind="unaligned", ref="ReD"):
        return one(
            "T67_causal_regional_future_paired",
            left=c,
            right=ref,
            kind=kind,
            metric=f"{m}_{h}",
            rule="complete3",
        )

    t["S22"] = []
    for c, h in (("PAL", 1), ("PAL", 2), ("PAL", 3), ("ReD", 3), ("Anchor", 3)):
        d, r = [
            future(c, h, "global_17class", kind, "O_" + c)
            for kind in ("unaligned", "compensated")
        ]
        t["S22"].append(
            [
                float(d["right_abs"]),
                float(d["left_abs"]),
                *estimate(d),
                float(r["left_abs"]),
                *estimate(r),
            ]
        )
    for h in (1, 2, 3):
        t["S22"].append(
            flatten(
                estimate(future("PAL", h, m))
                for m in (
                    "global_17class",
                    "current_hidden_iou",
                    "current_changed50_iou",
                )
            )
        )


def check(output):
    data = main_tables()
    controls(data)
    secondary(data, output)
    pose(data)
    expected = json.loads((BASE / "display.json").read_text())
    assert (
        set(data)
        == set(expected)
        == {"I", "II", "III", *(f"S{i}" for i in range(1, 23))}
    )
    total = 0
    errors = []
    with (output / "table_values.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "row", "numeric_position", "reported", "recovered"])
        for table, rows in expected.items():
            for i, (published, computed) in enumerate(
                zip(rows, data[table], strict=True), 1
            ):
                for j, (text, value) in enumerate(
                    zip(published, computed, strict=True), 1
                ):
                    decimals = len(text.partition(".")[2])
                    if round(value, decimals) != float(text):
                        errors.append((table, i, j, text, value))
                    total += 1
                    writer.writerow([table, i, j, text, value])
    if errors:
        raise ValueError((len(errors), errors[:10]))
    print(
        f"{len(data)} tables: {total} numeric entries match at displayed precision.",
        flush=True,
    )
