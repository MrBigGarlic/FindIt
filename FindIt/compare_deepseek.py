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
    rows = []
    for q in sample:
        row = {'query_id':q['id'], 'target_id':q['target_id']}
        for method in ('B','D'):
            request = {k:q[k] for k in FEATURES}
            start = perf_counter()
            result = demo.search(dict(request, method=method, metadata=True))
            if result['status'] == 'unavailable':
                raise SystemExit(result['message'])
            row[method] = {'shown':[r['id'] for r in result['candidates']],
                           'seconds':round(perf_counter()-start, 3)}
        rows.append(row)
        print(f'{len(rows)}/{len(sample)}', flush=True)
    summary = {}
    for method in ('B','D'):
        summary[method] = {'known':12, 'absent':4,
            'shown_correct':sum(q['target_id'] in q[method]['shown'] for q in rows if q['target_id']),
            'false_alerts':sum(bool(q[method]['shown']) for q in rows if not q['target_id']),
            'median_seconds':statistics.median(q[method]['seconds'] for q in rows)}
    report = {'model':MODEL, 'sampling_seed':234027, 'scope':'Paired synthetic pilot, 12 known and 4 absent, metadata enabled. Both methods use the same local shortlist. Requests are serial and timing includes network time for the API.', 'summary':summary, 'queries':rows}
    (ROOT/'results/deepseek_pilot.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(summary))

if __name__ == '__main__':
    main()
