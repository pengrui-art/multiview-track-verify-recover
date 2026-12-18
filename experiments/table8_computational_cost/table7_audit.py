"""Recreate Table 7 with Python 3.11+ and the bundled stage and query records."""
from pathlib import Path
import csv
import io
import json
import math
import statistics as st
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
GIB = 2**30
VLM = ("local", "scene", "links", "parts", "background")
GPU = ("raw", "align", "recovery", "contrast", *VLM)
RECIPES = {
    "base": ("emit_base",),
    "dual": ("align", "local", "scene", "fuse_dual", "emit_dual"),
    "verify": ("align", "local", "fuse_verify", "emit_verify"),
    "full": ("align", "local", "fuse_verify", "recovery", "links", "parts",
             "assemble", "contrast", "background", "selection", "emit_full"),
}
STAGES = tuple(dict.fromkeys(["raw"] + [s for recipe in RECIPES.values() for s in recipe]))
NAMES = dict(base="SceneDiff, local", dual="Global + local", verify="Verification", full="Full method")
FROZEN_Q = dict(base=0, dual=6626+6262, verify=6262, full=6262+28735)
INTS = ("lane", "gpu", "peak", "reserved", "resident", "n1", "n2", "tracks", "prior_tracks",
        "queries", "n_local", "n_global", "groups", "n_links", "n_parts", "n_obj", "n_bg",
        "n_tracks", "n_pixel", "n_r4", "n_selected", "matched_tracks")
BOOLS = ("frames_identical", "sam_bytes_identical", "exact", "same_masks")

def check(ok, *msg):
    if not ok:
        raise ValueError(msg)

def parse(row):
    out = {k: v for k, v in row.items() if v != ""}
    for key in out:
        if key in INTS:
            out[key] = int(out[key])
            check(out[key] >= 0, key, out)
        elif key in ("seconds", "decode_s"):
            out[key] = float(out[key])
            check(math.isfinite(out[key]) and out[key] > 0, key, out)
        elif key in BOOLS:
            out[key] = {"True": True, "False": False}[out[key]]
    return out

def expected_gpu(stage,scene,lane,restart):
    if not restart or stage in ("raw","align","recovery","emit_base"):
        return lane+1
    if scene in restart["completed"] and stage not in ("contrast","background","selection","emit_full"):
        return lane+1
    return restart["resumed_gpu_by_lane"][lane]

def validate(rows, scene, split, lane, restart=None):
    check(set(rows) == set(STAGES), scene, set(rows)^set(STAGES))
    for stage, r in rows.items():
        check(r["split"] == split and r["lane"] == lane and r["gpu"] == expected_gpu(stage,scene,lane,restart), scene, stage)
        check(r["reserved"] >= r["peak"] >= r.get("resident", 0)
              and (r["peak"] > 0) == (stage in GPU), scene, stage)
        if restart and stage in GPU:
            before = stage in ("raw","align","recovery") or (stage in VLM[:4] and scene in restart["completed"])
            check((r["time_utc"] < restart["fault_utc"]) == before,scene,stage,'resume time')
        check(("queries" in r) == (stage in VLM), stage, scene)
    a, b, c, d = (rows[k] for k in ("raw", "align", "recovery", "contrast"))
    check(a["frames_identical"] and a["n1"] and a["n2"] and a["seconds"] >= a["decode_s"], scene)
    check(a["matched_tracks"] <= min(a["tracks"],a["prior_tracks"])
          and a["same_masks"] == (a["matched_tracks"] == a["tracks"] == a["prior_tracks"])
          and (not a["exact"] or a["same_masks"]), scene, "initial masks")
    check(b["n_local"] <= b["n_global"] and b["groups"] <= b["n_global"], scene)
    expected = (b["n_local"], b["n_global"], c["n_links"], c["n_parts"], d["n_obj"]+d["n_bg"])
    check(tuple(rows[k]["queries"] for k in VLM) == expected, scene, "queries")
    for m in ("base", "dual", "verify"):
        e = rows["emit_" + m]
        check(e["n_tracks"] == e["n_pixel"] == a["tracks"], scene, m)
    e = rows["emit_full"]
    check(e["n_pixel"] <= e["n_tracks"] == rows["selection"]["n_selected"]
          <= rows["assemble"]["n_r4"], scene, "selected tracks")

def audit_accuracy_counts(path,by):
    totals = Counter()
    found = set()
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            sc = row['scene_name']
            check(sc in by and sc not in found and by[sc]['raw']['split']==row['split'],
                  sc, 'accuracy scene')
            found.add(sc)
            values = {tag:int(row[tag]) for tag in VLM}
            check(min(values.values())>=0 and values['local']<=values['scene'],sc,'accuracy queries')
            totals.update(values)
    check(found==set(by),'accuracy coverage')
    for name,recipe in RECIPES.items():
        check(sum(totals[k] for k in recipe)==FROZEN_Q[name],name,'accuracy total')


def read(root):
    manifest = json.loads((root/"manifest.json").read_text())
    scenes = manifest["scenes"]
    check(len(scenes)==len({x["scene"] for x in scenes})==250 and
          Counter(x["split"] for x in scenes)=={"varied":150, "kitchen":100}, "splits")
    by = defaultdict(dict)
    with (root/"table7_stages.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            r = parse(x)
            check(r["stage"] not in by[r["scene"]], "duplicate", r["scene"], r["stage"])
            by[r["scene"]][r["stage"]] = r
    check(set(by)=={x["scene"] for x in scenes} and manifest["warmup"] not in by, "scene set")
    restart = None
    plan = root/"restart7.json"
    if plan.is_file():
        restart = json.loads(plan.read_text())
        check(len(restart["completed"])==len(set(restart["completed"]))==96 and set(restart["completed"])<=set(by)
              and restart["resumed_gpu_by_lane"]==[1,3,3],"resume mapping")
    split_counts = Counter()
    for x in scenes:
        sc = x["scene"]
        check(x["lane"] == split_counts[x["split"]] % 3, sc, "assignment")
        split_counts[x["split"]] += 1
        validate(by[sc], sc, x["split"], x["lane"], restart)
    audit_accuracy_counts(root/"accuracy_queries.csv",by)
    return by

def costs(by):
    for sc, stages in by.items():
        a = stages["raw"]
        for name, recipe in RECIPES.items():
            cached = [stages[k] for k in recipe]
            full = [a, *cached]
            devices = sorted(set(r["gpu"] for r in full if r["peak"]>0))
            data = dict(scene=sc, split=a["split"], gpu_ids="|".join(map(str,devices)), method=name,
                        queries=sum(r.get("queries", 0) for r in cached))
            for tag, parts in [("full", full), ("cached", cached)]:
                heaviest = max(parts, key=lambda r:r["peak"])
                data[tag+"_s"] = round(math.fsum(r["seconds"] for r in parts), 9)
                data[tag+"_peak_bytes"] = heaviest["peak"]
                data[tag+"_peak_stage"] = heaviest["stage"] if heaviest["peak"] else "CPU"
            yield data

def distribution(values):
    q = st.quantiles(values,n=100,method="inclusive")
    return dict(median_s=st.median(values), p25_s=q[24], p75_s=q[74],
                p90_s=q[89], mean_s=st.mean(values))

def aggregate(by, observations):
    a = [r["raw"] for r in by.values()]
    drift = {key:sum(r[key] for r in a) for key in (*BOOLS,"tracks","prior_tracks","matched_tracks")}
    drift["same_count"] = sum(r["tracks"]==r["prior_tracks"] for r in a)
    stages = {}
    for k in STAGES:
        data = [r[k] for r in by.values()]
        mx = max(data, key=lambda r:r["peak"])
        stages[k] = dict(**distribution([r["seconds"] for r in data]),
                         total_s=math.fsum(r["seconds"] for r in data),
                         queries=sum(r.get("queries",0) for r in data),
                         peak_GiB=mx["peak"]/GIB, peak_scene=mx["scene"] if mx["peak"] else None)
    methods = {}
    for name in RECIPES:
        data = [r for r in observations if r["method"] == name]
        n = len(data)
        queries = sum(r["queries"] for r in data)
        m = dict(n=n, queries=queries, mean_queries=queries/n,
                 accuracy_run_queries=FROZEN_Q[name], accuracy_run_mean=FROZEN_Q[name]/n)
        for tag in ("full", "cached"):
            peak = tag + "_peak_bytes"
            mx = max(data, key=lambda r:r[peak])
            m[tag] = dict(**distribution([r[tag+"_s"] for r in data]),
                          peak_bytes=mx[peak], peak_GiB=mx[peak]/GIB,
                          peak_stage=mx[tag+"_peak_stage"], peak_scene=mx["scene"] if mx[peak] else None)
        m["raw_fraction_total_s"] = stages["raw"]["total_s"]/math.fsum(r["full_s"] for r in data)
        methods[name] = m
    # Pair scenes before taking medians. Integer nanoseconds avoid cancellation.
    times={(r["scene"],r["method"]):round(r["full_s"]*1e9) for r in observations}
    paired={}
    for after,before in [("verify","base"),("dual","verify"),("full","verify")]:
        delta=[times[sc,after]-times[sc,before] for sc in by]
        paired[after+"-"+before]=dict(median_paired_s=st.median(delta)/1e9,
                                      positive_scenes=sum(d>0 for d in delta))
    total_delta = math.fsum(times[sc,"full"]-times[sc,"verify"] for sc in by)/1e9
    feature_s = stages["recovery"]["total_s"]+stages["contrast"]["total_s"]
    overhead = dict(total_added_s=total_delta, candidate_and_contrast_s=feature_s,
                    candidate_and_contrast_pct=100*feature_s/total_delta)
    return dict(n_scenes=len(by),n_records=sum(map(len,by.values())),proposal_comparison=drift,
                recovery_overhead=overhead,
                paired_changes=paired,
                stages=stages, methods=methods)

def display(name,m):
    def seconds(x):
        return "$<0.01$" if x<.01 else f"{x:.2f}"
    f,c = m["full"],m["cached"]
    return [NAMES[name], seconds(f["median_s"]), seconds(c["median_s"]),
            f'{f["peak_GiB"]:.2f}',f'{c["peak_GiB"]:.2f}', f'{m["mean_queries"]:.2f}' if m["queries"] else "0"]

def build(root, write=False):
    by = read(root)
    data = list(costs(by))
    result = aggregate(by,data)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    rows = [" & ".join(display(k,m))+r"\\" for k,m in result["methods"].items()]
    if write:
        (root/"table7_scenes.csv").write_text(out.getvalue())
        (root/"table7_results.json").write_text(json.dumps(result,indent=2)+"\n")
    else:
        check((root/"table7_scenes.csv").read_text()==out.getvalue(), "scene costs")
        reference = json.loads((root/"table7_results.json").read_text())
        check(result == reference, "summary statistics")
        tab = root.parent/"tables/cost.tex"
        if tab.is_file():
            tex = tab.read_text()
            check(all(tex.count(row)==1 for row in rows), "manuscript mismatch")
    print(f'{len(by)} scenes, {result["n_records"]} timed stages, {len(data)} method-scene totals.')
    print("\n".join(rows))
    return result

if __name__=="__main__":
    build(HERE)
