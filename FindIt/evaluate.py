"""Development-only selection; export complete held-out ranks and decision evidence."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

from retrieval import Retriever

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
FEATURES = ('text', 'category', 'colour', 'location', 'day')
RISK_BUDGET = 0.125  # at most 3 of 24 dev unmatched queries
SCORE_GRID = [-1.0] + [i / 100 for i in range(101)] + [1.01]
GAP_GRID = [0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20]

def read(path):
    return json.loads(path.read_text())

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def rank_split(engine, records, queries, meta):
    by_id = {r['id']: r for r in records}
    rows = []
    # Report warmed-index, uncached-query wall time, including full ranking.
    engine.clear_query_cache()
    engine.rank(dict.fromkeys(FEATURES) | {'text': 'blue pouch'}, metadata=meta, limit=len(records))
    for q in queries:
        clean = {k:q[k] for k in FEATURES}
        engine.clear_query_cache()
        start = perf_counter()
        ranked = engine.rank(clean, metadata=meta, limit=len(records))
        ms = (perf_counter()-start)*1000
        ids = [r['id'] for r in ranked]
        if len(ids) != len(by_id) or set(ids) != set(by_id):
            raise ValueError('Expected every candidate exactly once')
        if any(ranked[i]['score'] < ranked[i+1]['score'] for i in range(len(ranked)-1)):
            raise ValueError('Scores are not descending')
        target = q['target_id']
        rows.append(dict(query_id=q['id'], target_id=target or '', wording_style=q['wording_style'],
                         scenario=q['scenario'], case_type=q['case_type'], reserved_template=q['reserved_template'],
                         rank=ids.index(target)+1 if target else 0, top1=ids[0], top5=' '.join(ids[:5]),
                         score=ranked[0]['score'], gap=ranked[0]['score']-ranked[1]['score'],
                         milliseconds=ms))
    return rows

def admitted(r, score, gap):
    return r['score'] >= score and r['gap'] >= gap

def calibrate(rows, allow_gap):
    # Maximise matched queries with a displayed correct top-five result, subject to
    # the unmatched warning budget. Ties: fewer false alerts, then smaller gap/score.
    n_open = sum(not r['rank'] for r in rows)
    best, chosen = None, None
    for gap in GAP_GRID if allow_gap else [0]:
        for threshold in SCORE_GRID:
            kept = [r for r in rows if admitted(r,threshold,gap)]
            false = sum(r['rank']==0 for r in kept)
            hits = sum(0<r['rank']<=5 for r in kept)
            if false > n_open*RISK_BUDGET: continue
            key = (hits,-false,-gap,-threshold)
            if best is None or key>best:
                best, chosen = key, dict(score=threshold,gap=gap)
    if chosen is None: raise ValueError('No feasible threshold')
    return chosen

def metrics(rows, policy):
    known = [r for r in rows if r['rank']]
    absent = [r for r in rows if not r['rank']]
    keep = lambda r: admitted(r, **policy)
    hits = sum(r['rank']<=5 for r in known)
    shown = sum(keep(r) and r['rank']<=5 for r in known)
    false = sum(keep(r) for r in absent)
    return dict(known=len(known), absent=len(absent), raw_hits=hits, shown_hits=shown,
                false_alerts=false, recall5=hits/len(known) if known else None,
                mrr=statistics.mean(1/r['rank'] for r in known) if known else None,
                shown_recall5=shown/len(known) if known else None,
                fpr=false/len(absent) if absent else None,
                median_ms=statistics.median(r['milliseconds'] for r in rows))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method',choices=['A','B'],required=True)
    parser.add_argument('--model-dir')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    records, queries = [read(DATA / n) for n in ('records.json','queries.json')]
    if args.method == 'B':
        calibration_file = OUT/'B_calibration_policies.json'
        if not calibration_file.is_file():
            parser.error('Run gate_fit.py once to generate the semantic display policy.')
        dev_policies = read(calibration_file)
    else:
        dev_policies = {}
    summary, slices = [], []
    for split in ['dev','test']:
        pool = [r for r in records if r['split']==split]
        batch = [q for q in queries if q['split']==split]
        # Explicit allowlist: labels, wording and scenario tags stay outside retriever.
        index = [{k:r[k] for k in ('id',)+FEATURES} for r in pool]
        engine = Retriever(index, method=args.method, model_dir=args.model_dir)
        for meta in (True,False):
            name = args.method + ('_fields' if meta else '_text')
            print(split,name,len(pool),len(batch),flush=True)
            rows = rank_split(engine,pool,batch,meta)
            if split=='dev' and args.method=='A':
                dev_policies[name] = {rule:calibrate(rows,rule=='score_gap') for rule in ('score_only','score_gap')}
            policies = dev_policies[name]
            for rule,policy in policies.items():
                s = metrics(rows,policy)
                summary.append(dict(split=split,method=name,policy=rule,**policy,**s))
            for r in rows:
                r['shown'] = admitted(r,**policies['score_gap'])
            table(OUT/f'{split}_{name}_queries.csv',rows)
            if split=='test':
                groups = {k:sorted({r[k] for r in rows}) for k in ['wording_style','scenario','case_type','reserved_template']}
                for k,vs in groups.items():
                    for v in vs:
                        selected=[r for r in rows if r[k]==v]
                        if selected:
                            slices.append(dict(method=name,slice=k,value=v,**metrics(selected,policies['score_gap'])))
    dump(OUT/f'{args.method}_policies.json',dev_policies)
    table(OUT/f'{args.method}_summary.csv',summary)
    table(OUT/f'{args.method}_slices.csv',slices)
    dump(OUT/f'{args.method}_run.json',dict(python=sys.version,platform=platform.platform(),
         machine=platform.machine(),input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
         for p in (DATA/'records.json',DATA/'queries.json')},selected_on='four synthetic calibration registries' if args.method=='B' else 'dev',
         calibration_summary='B_calibration_summary.json' if args.method=='B' else None,
         dev_false_alert_budget=0.06 if args.method=='B' else RISK_BUDGET,score_grid=SCORE_GRID,gap_grid=GAP_GRID))
if __name__ == '__main__':
    main()
