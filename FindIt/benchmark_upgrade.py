"""Compare two local FindIt releases on identical inputs. Run on an idle machine."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FEATURES = ("text", "category", "colour", "location", "day")
SEED = 20261121
REPLICATION_SEED = 234099

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")

def load_retriever(version):
    path = ROOT / ("benchmarks/baseline_20261119.py" if version == "baseline" else "retrieval.py")
    spec = importlib.util.spec_from_file_location("findit_" + version, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Retriever

def data_view(records, queries):
    visible = ("id", *FEATURES)
    pool = [{f:r[f] for f in visible} for r in records if r["split"] == "test"]
    batch = [q for q in queries if q["split"] == "test"]
    return pool, batch

def ms_since(start):
    return (perf_counter_ns() - start) / 1e6

def timed_rank(engine, q):
    start = perf_counter_ns()
    result = engine.rank(q, metadata=True, limit=5)
    return ms_since(start), result

def timing_trial(version, method):
    import numpy as np
    pool, batch = data_view(*(read(ROOT / "data" / name) for name in ("records.json","queries.json")))
    sample = random.Random(SEED).sample(batch, 96)
    fields = [{f:r[f] for f in FEATURES} for r in sample]
    model = load_retriever("updated" if version=="updated_fresh" else version)
    start = perf_counter_ns()
    engine = model(pool, method=method)
    build_ms = ms_since(start)
    first_ms, _ = timed_rank(engine, {"text":"found on campus"})
    cold_queries, repeats = [], []
    for q in fields:
        engine.clear_query_cache()
        elapsed, first = timed_rank(engine,q)
        second_elapsed, second = timed_rank(engine,q)
        assert [r["id"] for r in first] == [r["id"] for r in second]
        assert np.allclose([r["score"] for r in first],[r["score"] for r in second],rtol=0,atol=1e-8)
        cold_queries.append(elapsed)
        repeats.append(second_elapsed)
    return {"index_build_ms":build_ms,"first_query_ms":first_ms,"uncached_ms":cold_queries,"repeat_ms":repeats}

def stats(numbers):
    numbers = sorted(numbers)
    return {"n":len(numbers),"median_ms":statistics.median(numbers),"p95_ms":numbers[math.ceil(len(numbers)*.95)-1]}

def timing():
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    trials = []
    for method in ("A","B"):
        sequence = ["baseline","updated","updated","baseline"] if method=="A" else ["baseline","updated","updated_fresh","updated_fresh","updated","baseline"]
        for version in sequence:
            cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker",version,"--method",method]
            worker_env = dict(env)
            if version=="updated_fresh":
                worker_env["FINDIT_IGNORE_SHIPPED_INDEX"] = "1"
            else:
                worker_env.pop("FINDIT_IGNORE_SHIPPED_INDEX",None)
            out=subprocess.run(cmd,env=worker_env,capture_output=True,text=True)
            if out.returncode:
                raise RuntimeError(out.stderr)
            trials.append({"version":version,"method":method,**json.loads(out.stdout)})
    rows = []
    for method in ("A","B"):
        for version in (["baseline","updated"] if method=="A" else ["baseline","updated","updated_fresh"]):
            selected = [t for t in trials if t["version"]==version and t["method"]==method]
            row = {"version":version,"method":method}
            for key in ("index_build_ms","first_query_ms"):
                row[key]=statistics.median(t[key] for t in selected)
            for key in ("uncached_ms","repeat_ms"):
                vals = [x for t in selected for x in t[key]]
                row[key]=stats(vals)
            rows.append(row)
    from importlib.metadata import version as pkg_version
    report = dict(platform=platform.platform(),python=platform.python_version(),numpy=pkg_version("numpy"),
              onnxruntime=pkg_version("onnxruntime"),records=sum(r["split"]=="test" for r in read(ROOT/"data/records.json")),query_sample=96,query_seed=SEED,
              unit="milliseconds",methodology="Two fresh interpreters per mode, mirrored execution order. updated uses the distributed registry index; updated_fresh disables it to force encoding. Normal rank() top 5 with metadata, warmed index, cleared query cache then immediate repeat. Build includes first ONNX import and registry indexing; disk reads can use the OS filesystem cache. Excludes webserver and rendering.",rows=rows)
    write(RESULTS/"upgrade_latency.json", report)
    print(json.dumps(rows,indent=2))

def replication():
    from data import build_data
    from evaluate import rank_split, metrics
    from gate_fit import calibration_pools
    blocked_profiles, blocked_ids = set(), set()
    list(calibration_pools(all_profiles=blocked_profiles, all_ids=blocked_ids))
    # Also exclude profiles from the interim synthetic replication.
    interim_profiles = set()
    interim_data = build_data.generate(SEED, collected_profiles=interim_profiles)
    blocked_profiles.update(interim_profiles)
    blocked_ids.update(r["id"] for rows in interim_data for r in rows)
    audit_profiles = set()
    records, queries = build_data.generate(REPLICATION_SEED,blocked_profiles=blocked_profiles,
                blocked_ids=blocked_ids,collected_profiles=audit_profiles)
    assert blocked_profiles.isdisjoint(audit_profiles)
    assert blocked_ids.isdisjoint(r["id"] for r in records+queries)
    build_data.validate(records,queries)
    pool, batch = data_view(records,queries)
    record_full = [r for r in records if r["split"]=="test"]
    results = {}
    case_rows = []
    for v,path in [("baseline",ROOT/"benchmarks/baseline_B_policies.json"),("updated",RESULTS/"B_policies.json")]:
        policy=read(path)["B_fields"]["score_gap"]
        engine=load_retriever(v)(pool,method="B")
        rows=rank_split(engine,record_full,batch,True)
        totals=metrics(rows,policy)
        del totals["median_ms"]
        results[v]={"policy":policy,**totals}
        for r in rows:
            case_rows.append(dict(version=v,query_id=r["query_id"],target=r["target_id"],rank=r["rank"],
                             displayed=r["score"]>=policy["score"] and r["gap"]>=policy["gap"]))
    with (RESULTS/"upgrade_replication_queries.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)
    # Both reports from one matched physical item move together. For absent
    # reports the sampling unit is one query. Intervals are conditional on this pool.
    from collections import defaultdict
    import numpy as np
    paired={}
    for r in case_rows:
        paired.setdefault(r['query_id'],{})[r['version']] = r
    delta={}
    rng=np.random.default_rng(2340)
    for name in ('raw_top5','displayed_top5','absent_alert'):
        clusters=defaultdict(list)
        for q,(a,b) in ((q,(z['baseline'],z['updated'])) for q,z in paired.items()):
            if bool(a['target']) == (name=='absent_alert'):
                continue
            def hit(r):
                if name=='absent_alert':
                    return int(r['displayed'])
                return int(0<r['rank']<=5 and (name=='raw_top5' or r['displayed']))
            clusters[a['target'] or q].append(hit(b)-hit(a))
        vals=np.array([np.mean(x) for x in clusters.values()])
        draws=rng.choice(vals,(5000,len(vals)),replace=True).mean(axis=1)
        delta[name]=dict(estimate=float(vals.mean()),percentile95=np.quantile(draws,[.025,.975]).tolist(),clusters=len(vals))
    summary={"paired_changes":delta,"seed":REPLICATION_SEED,"pool":len(pool),"generator_sha256":hashlib.sha256((ROOT/"data/build_data.py").read_bytes()).hexdigest(),
        "scope":"Fresh seed declared before seeing model outcomes. Same English synthetic generator, independent resampling, no new human or institution data. No tuning on this sample. No overlapping latent item profiles or IDs with the original, calibration, or interim replication data. Prior course test was used in earlier iterations.", "B_fields":results}
    write(RESULTS/"upgrade_replication.json",summary)
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=["baseline","updated","updated_fresh"], help=argparse.SUPPRESS)
    parser.add_argument("--method",choices=["A","B"],default="B",help=argparse.SUPPRESS)
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--replication",action="store_true")
    a=parser.parse_args()
    if a.worker:
        print(json.dumps(timing_trial(a.worker,a.method)))
    elif a.timing or a.replication:
        if a.timing: timing()
        if a.replication: replication()
    else:
        parser.error("Choose --timing, --replication, or both")
