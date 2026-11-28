"""Run a small paired, paid API demo on reproducibly sampled synthetic queries."""
import json
import random
import statistics
from pathlib import Path
from time import perf_counter

from demo import Demo, FEATURES
from deepseek_review import MODEL

ROOT = Path(__file__).resolve().parent


def main():
    queries = [q for q in json.loads((ROOT/'data/queries.json').read_text()) if q['split'] == 'test']
    rng = random.Random(234027)
    sample = []
    for case, n in [('matched',12), ('unmatched_near',3), ('unmatched_novel_category',1)]:
        sample.extend(rng.sample(sorted((q for q in queries if q['case_type'] == case),
                                        key=lambda q: q['id']), n))
    rng.shuffle(sample)
    demo = Demo(ROOT)
    # Open the local index before timing a request, as in a running demo.
    demo.search(dict(text="warm up", method="B", metadata=True))
    rows = []
    for q in sample:
        row = {'query_id':q['id'], 'target_id':q['target_id']}
        for method in ('B','D'):
            request = {k:q[k] for k in FEATURES}
            start = perf_counter()
            result = demo.search(dict(request, method=method, metadata=True))
            if result['status'] == 'unavailable':
                row[method] = {'error':result['message']}
                continue
            row[method] = {'shown':[r['id'] for r in result['candidates']],
                           'ranked':[r['id'] for r in result['ranked']],
                           'seconds':round(perf_counter()-start, 4)}
        rows.append(row)
        print(f'{len(rows)}/{len(sample)}', 'ok' if 'error' not in row['D'] else row['D']['error'], flush=True)
        draft = ROOT/'results/independent_pilot.partial.json'
        draft.write_text(json.dumps(rows, indent=2)+'\n')
    complete = [row for row in rows if all("error" not in row[m] for m in ("B","D"))]
    summary = {}
    for method in ("B", "D"):
        summary[method] = {
            "known":sum(bool(q["target_id"]) for q in complete),
            "absent":sum(not q["target_id"] for q in complete),
            "raw_hits":sum(q["target_id"] in q[method]["ranked"] for q in complete if q["target_id"]),
            "shown_correct":sum(q["target_id"] in q[method]["shown"] for q in complete if q["target_id"]),
            "false_alerts":sum(bool(q[method]["shown"]) for q in complete if not q["target_id"]),
            "unavailable":sum("error" in row[method] for row in rows),
            "median_seconds":statistics.median(q[method]["seconds"] for q in complete) if complete else None}
    report = {'model':MODEL, 'registry_size':len(demo.records),  'sampling_seed':234027, 'scope':'Paired synthetic pilot, 12 known and 4 absent, metadata enabled. Both independently rank all held-out records with the same visible fields. Local index warmed. Requests are serial and timing includes network time for the API.', 'summary':summary, 'queries':rows}
    (ROOT/'results/independent_pilot.json').write_text(json.dumps(report, indent=2)+'\n')
    draft.unlink(missing_ok=True)
    print(json.dumps(summary))

if __name__ == '__main__':
    main()
