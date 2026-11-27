"""Fit the B display rule on four separately generated deployment-size English pools."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from data import build_data
from evaluate import FEATURES, SCORE_GRID, GAP_GRID
from retrieval import Retriever

ROOT = Path(__file__).resolve().parent
SEEDS = [234071,234072,234073,234074]
MAX_POOL_FPR = 0.10
MAX_OVERALL_FPR = 0.06


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',',':')).encode()).hexdigest()


def calibration_pools(*, all_profiles=None, all_ids=None):
    """Yield the fitting pools; optional sets receive all exclusions after iteration."""
    blocked_profiles = set()
    original = build_data.generate(collected_profiles=blocked_profiles)
    for name, rows in zip(('records.json','queries.json'),original):
        if rows != json.loads((ROOT/'data'/name).read_text()):
            raise ValueError('Current release does not match the original generator and seed.')
    blocked_ids = {r['id'] for rows in original for r in rows}
    seen_inputs = {tuple(r[k] for k in FEATURES) for rows in original for r in rows}
    for seed in SEEDS:
        fresh = set()
        data = build_data.generate(seed, blocked_profiles=blocked_profiles,
                                   blocked_ids=blocked_ids,collected_profiles=fresh)
        build_data.validate(*data)
        ids = {r['id'] for rows in data for r in rows}
        assert not ids.intersection(blocked_ids) and not fresh.intersection(blocked_profiles)
        blocked_profiles.update(fresh)
        blocked_ids.update(ids)
        pool, queries = [[r for r in rows if r['split']=='test'] for rows in data]
        available = [tuple(r[k] for k in FEATURES) for rows in (pool,queries) for r in rows]
        repeat = sum(v in seen_inputs for v in available)
        seen_inputs.update(available)
        audit = dict(seed=seed, registry=len(pool), queries=len(queries),
                     known=sum(bool(q['target_id']) for q in queries),
                     absent=sum(not q['target_id'] for q in queries),
                     scenarios=sorted({r['scenario'] for r in pool}),
                     reserved_frames=sum(q['reserved_template'] for q in queries),
                     scoped_id_collisions=0, latent_profile_collisions=0,
                     repeated_visible_inputs_from_earlier_cohorts=repeat,
                     registry_sha256=sha(pool),queries_sha256=sha(queries))
        yield seed,pool,queries,audit
    if all_profiles is not None:
        all_profiles.update(blocked_profiles)
    if all_ids is not None:
        all_ids.update(blocked_ids)


def score_pool(records, queries, model_dir):
    # Never send split flags, semantic profiles, target or scenario to the model.
    engine=Retriever([{k:r[k] for k in ('id',*FEATURES)} for r in records],'B',model_dir)
    for q in queries:
        visible={k:q[k] for k in FEATURES}
        for name, fields in [('B_fields',True),('B_text',False)]:
            top=engine.rank(visible,metadata=fields,limit=5)
            yield name,dict(query_id=q['id'],known=q['target_id'] is not None,
                            hit=any(t['id']==q['target_id'] for t in top),
                            score=top[0]['score'],gap=top[0]['score']-top[1]['score'])


def fit(rows,allow_gap):
    seed=np.array([r['seed'] for r in rows])
    absent=np.array([not r['known'] for r in rows])
    hit=np.array([r['hit'] for r in rows])
    scores=np.array([r['score'] for r in rows])
    gaps=np.array([r['gap'] for r in rows])
    masks=[(seed==s)&absent for s in SEEDS]
    best=None
    for g in GAP_GRID if allow_gap else [0]:
        for threshold in SCORE_GRID:
            keep=(gaps>=g)&(scores>=threshold)
            fp=int(np.count_nonzero(keep & absent))
            if fp > MAX_OVERALL_FPR*sum(absent): continue
            if any(np.count_nonzero(keep&m)>MAX_POOL_FPR*np.count_nonzero(m) for m in masks): continue
            key=(int(np.count_nonzero(keep & hit)),-fp,-g,-threshold)
            if best is None or key>best: best=key
    if best is None: raise RuntimeError('Expected a feasible always-warn decision.')
    policy={'score':-best[3],'gap':-best[2]}
    keep=(gaps>=policy['gap']) & (scores>=policy['score'])
    counts=[dict(seed=s,shown_correct=int(np.sum(keep&hit&(seed==s))),false_alerts=int(np.sum(keep&m)))
            for s,m in zip(SEEDS,masks)]
    return policy,counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir')
    args=p.parse_args()
    all_rows={'B_fields':[], 'B_text':[]}
    audits=[]
    for seed,pool,queries,audit in calibration_pools():
        print(seed, audit['registry'], audit['queries'],flush=True)
        audits.append(audit)
        for name,row in score_pool(pool,queries,args.model_dir):
            all_rows[name].append({'seed':seed,**row})
    policies={}
    counts={}
    for key,rows in all_rows.items():
        policies[key]={}
        counts[key]={}
        for name in ['score_only','score_gap']:
            policies[key][name],counts[key][name]=fit(rows,name=='score_gap')
    report=dict(seeds=SEEDS,max_pooled_fpr=MAX_OVERALL_FPR,max_per_pool_fpr=MAX_POOL_FPR,
                pools=audits,counts=counts,policies=policies)
    out=ROOT/'results'
    (out/'B_calibration_policies.json').write_text(json.dumps(policies,indent=2)+'\n')
    (out/'B_calibration_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'B_calibration_queries.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['variant','seed','query_id','known','hit','score','gap'])
        writer.writeheader()
        for variant,rows in all_rows.items():
            writer.writerows(dict(variant=variant,**r) for r in rows)
    print(policies,flush=True)
    print(counts['B_fields']['score_gap'],flush=True)

if __name__=='__main__':
    main()
