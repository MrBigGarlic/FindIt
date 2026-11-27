"""Rebuild descriptive tables, case records and a figure from saved query-level scores."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
def readcsv(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream))

def writecsv(name, rows):
    with (OUT/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def build():
    summaries = [r for m in 'AB' for r in readcsv(m+'_summary.csv') if r['split']=='test' and r['policy']=='score_gap']
    writecsv('test_overview.csv', summaries)
    slices = [r for m in 'AB' for r in readcsv(m+'_slices.csv') if r['method'].endswith('_fields')]
    writecsv('test_breakdown.csv', slices)
    rows = {m:{r['query_id']:r for r in readcsv('test_'+m+'_fields_queries.csv')} for m in 'AB'}
    groups = defaultdict(list)
    for q,a in rows['A'].items():
        b = rows['B'][q]
        assert b['target_id']==a['target_id']
        if a['target_id']:
            groups[a['target_id']].append(int(int(b['rank'])<=5)-int(int(a['rank'])<=5))
    assert set(map(len,groups.values())) == {2}
    means = np.array([np.mean(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(2340)
    reps = rng.choice(means,(10000,len(means)),replace=True).mean(axis=1)
    p = dict(raw_recall5_difference=float(means.mean()), ci_95_percentile=np.quantile(reps,[.025,.975]).tolist(),
             unit='matched target item; both reports move together',clusters=len(means),bootstrap_reps=len(reps),
             scope='Descriptive sampling uncertainty within this synthetic generator, conditional on the registry.')
    (OUT/'paired_difference.json').write_text(json.dumps(p,indent=2)+'\n')
    records = {r['id']:r for r in json.loads((ROOT/'data/records.json').read_text())}
    queries = {r['id']:r for r in json.loads((ROOT/'data/queries.json').read_text())}
    def choose(test):
        return next((q for q in sorted(rows['B']) if test(rows['A'][q], rows['B'][q])), None)
    cases = {
        'English paraphrase retrieved':choose(lambda a,b:int(a['rank'])>5 and b['rank']=='1' and b['shown']=='True'),
        'true match withheld':choose(lambda a,b:b['rank']=='1' and b['shown']=='False'),
        'near-miss false alert':choose(lambda a,b:b['case_type']=='unmatched_near' and b['shown']=='True'),
        'matched item outside shortlist':choose(lambda a,b:int(b['rank'])>5)}
    result = []
    for label,q in cases.items():
        if q is None:
            continue
        a,b = rows['A'][q],rows['B'][q]
        result.append(dict(case=label, query=queries[q], lexical_rank=int(a['rank']) or None,
                           dense_rank=int(b['rank']) or None, displayed=b['shown']=='True',score=float(b['score']),
                           top_two_gap=float(b['gap']), true_record=records.get(b['target_id']),
                           top_ranked_record=records[b['top1']]))
    (OUT/'casebook.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return summaries, slices

def draw(summary,slices):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10.1,4.4),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.17,right=.96,bottom=.19,top=.78,wspace=.65)
    navy,teal = '#536576','#007867'
    names=['Lexical / text','Lexical / + fields','MiniLM / text','MiniLM / + fields']
    methods=['A_text','A_fields','B_text','B_fields']
    lookup={r['method']:r for r in summary}
    for i,m in enumerate(methods):
        v=float(lookup[m]['recall5'])*100
        ax.barh(i,v,color=navy if m[0]=='A' else teal,height=.56)
        ax.text(v+1.8,i,f'{v:.1f}%',va='center',fontsize=9)
    ax.set(yticks=range(4),yticklabels=names,xlim=(0,100),ylim=(3.65,-.65),xlabel='Known-item queries with target in top 5 (%)')
    ax.set_title('Ranking before warnings',loc='left',weight='bold',fontsize=12)
    bs = next(r for r in summary if r['method']=='B_fields')
    stat = [('Target in raw top 5',int(bs['raw_hits']),int(bs['known'])),
            ('Target in shown top 5',int(bs['shown_hits']),int(bs['known'])),
            ('Absent item: false alert',int(bs['false_alerts']),int(bs['absent']))]
    for i,(_,a,b) in enumerate(stat):
        v=100*a/b
        bx.barh(i,v,height=.5,color=teal if i<2 else '#a75131')
        bx.text(v+1.8,i,f'{a}/{b}',va='center',fontsize=9)
    bx.set(yticks=range(3),yticklabels=[s[0] for s in stat],xlim=(0,107),ylim=(2.65,-.65),xlabel='Queries in the relevant group (%)')
    bx.set_title('MiniLM with fields and warnings',loc='left',weight='bold',fontsize=12)
    fig.suptitle('FindIt on the English-only test registry',x=.045,ha='left',fontsize=16,weight='bold')
    for axis in (ax,bx):
        axis.spines[['top','left','right']].set_visible(False)
        axis.spines['bottom'].set_color('#bcc7c6')
        axis.set_xticks([0,25,50,75,100]); axis.tick_params(length=0,labelsize=9)
        axis.grid(axis='x',color='#e3e8e5',linewidth=.7); axis.set_axisbelow(True)
        axis.set_xlabel(axis.get_xlabel(),fontsize=9,labelpad=8)
    pool_size = sum(r['split']=='test' for r in json.loads((ROOT/'data/records.json').read_text()))
    fig.text(.045,.022,f'{pool_size} candidate items. Thresholds fixed before final evaluation. Missing-item alerts use a separate denominator.',fontsize=9,color='#445055')
    fig.savefig(OUT/'retrieval_results.png',dpi=180,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

if __name__ == '__main__':
    draw(*build())
