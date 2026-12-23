"""Check the timing ledger for Tables I and S8 and the scope of the pose forecasts."""
import csv, hashlib, json, math, statistics
from pathlib import Path
base = Path(__file__).resolve().parent

def rows(name):
    with (base / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def load_scope():
    data = rows("T67_causal_regional_future_paired.csv")
    scope = rows("forecast_scope.csv")
    assert len(data) == len(scope) == 630
    n = 0
    for line, (r, s) in enumerate(zip(data, scope), 2):
        assert int(s["csv_line"]) == line
        assert all(r[k] == s[k] for k in ("kind", "rule", "metric", "left", "right"))
        archived = r["kind"] == "intersection" and r["right"].startswith("O_")
        assert s["support"] == ("summary_only" if archived else "paired_keys")
        assert (s["s22"] == "yes") == (
            r["rule"] == "complete3" and (
              (r["kind"] in ("unaligned", "compensated") and r["right"] == "O_" + r["left"]
               and ((r["left"] == "PAL" and r["metric"] in ("global_17class_1", "global_17class_2", "global_17class_3"))
                    or (r["left"] in ("Anchor", "ReD") and r["metric"] == "global_17class_3")))
              or (r["kind"] == "unaligned" and r["left"] == "PAL" and r["right"] == "ReD"
                  and r["metric"][:-1] in ("global_17class_", "current_hidden_iou_", "current_changed50_iou_"))))
        n += int(archived)
    assert n == 126 and sum(r["s22"] == "yes" for r in scope) == 19
    assert scope[70]["metric"] == "global_iou_3" and scope[70]["s22"] == "no"
    assert float(data[70]["mean"]) < 0 and f'{float(data[70]["mean"]):.3f}' == '-0.962'
    return dict(paired_keys=630-n, summary_only=n, s22_comparisons=19, global_binary_E_D_csv_line=72)

def total(s):
    f, method, split = s["included_file"], s["method_id"], s["split"]
    src = rows(f)
    assert hashlib.sha256((base/f).read_bytes()).hexdigest() == s["included_sha256"]
    if f in ("update_timings.csv","T14_HYB2_timing.csv"):
        selected = [r for r in src if r["configuration"] == method and r.get("split", "confirm") == split]
        assert len(selected) == int(s["frames"]) == (4356 if split == "dev" else 8751)
        assert len({(r["scene"],r["seed"],r["frame_index"]) for r in selected}) == len(selected)
        assert len({r["scene"] for r in selected}) == (50 if split == "dev" else 100)
        assert len({r["seed"] for r in selected}) == 3
        return statistics.median(float(r["total_s"]) for r in selected)
    if f == "T66_timings_summary.csv":
        v, = [r["median"] for r in src if r["group"] == method + "_all" and r["metric"] == "total_s"]
    else:
        v, = [r["median_s"] for r in src if r["configuration"] == method and r["component"] == "total_s"]
    return float(v)

timings = rows("timing_sources.csv")
assert len(timings) == len({(s["split"],s["method_id"]) for s in timings}) == 20
assert len(rows("update_timings.csv")) == 61218
for r in timings:
    x = total(r)
    assert math.isclose(x,float(r["median_seconds"]),rel_tol=0,abs_tol=1e-12)
    assert f"{x:.2f}" == r["Table_I"] == r["Table_S8"]
report = dict(timings_matched=len(timings), archived_update_rows_added=61218, **load_scope())
out = base / "reproduced"
out.mkdir(exist_ok=True)
(out/"coverage.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
print(report)

