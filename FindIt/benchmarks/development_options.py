"""Reproduce both rounds of model selection on the development partition only."""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import baseline_20261119 as baseline
from evaluate import calibrate
from retrieval import content_text

BROAD_STOP = frozenset("""
a an the my me i mine as if for by it its had has have is was were be can could anyone
someone seen been found left lost missing picked up handed handed-in in on to of from
would like report looking please check at entry brought desk front received intake with
and here details detail identifying marks distinctive recorded identify remember mislaid
item where near might did our their there unfortunately think noticed these that looks
appears owner finder searching recovered reported believe
""".split())


def broad_text(text):
    words = re.findall("[a-z0-9]+", text.lower())
    return " ".join(w for w in words if w not in BROAD_STOP) or text


def inputs(name):
    return [x for x in json.loads((ROOT/"data"/name).read_text()) if x["split"] == "dev"]


def layer_vectors(encoder, texts):
    sentence, tokens = [], []
    for text in texts:
        t = encoder.tokenizer.encode(text)
        fields = {"input_ids": t.ids, "attention_mask": t.attention_mask,
                  "token_type_ids": t.type_ids}
        batch = {k: np.array([v], dtype=np.int64) for k, v in fields.items()}
        hidden = encoder.session.run(["last_hidden_state"], batch)[0][0]
        pooled = hidden.mean(axis=0)
        sentence.append(pooled/max(np.linalg.norm(pooled), 1e-12))
        active = hidden[1:-1] if len(hidden) > 2 else hidden
        tokens.append(active / np.maximum(np.linalg.norm(active, axis=1, keepdims=True), 1e-9))
    return np.stack(sentence), tokens


def compare(scores, targets):
    order = np.argsort(-scores, axis=1, kind='stable')
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    ranks = np.where(targets < 0, 0, (order == targets[:, None]).argmax(axis=1)+1)
    rows = [{"rank": int(rank), "score": float(s[0]), "gap":float(s[0]-s[1])}
            for rank,s in zip(ranks,sorted_scores)]
    gate = calibrate(rows, allow_gap=True)
    visible = (sorted_scores[:,0] >= gate["score"]) & (sorted_scores[:,0]-sorted_scores[:,1] >= gate["gap"])
    hit = (ranks>0) & (ranks<=5)
    return dict(raw=int(hit.sum()), shown=int((hit & visible).sum()),
                false=int(((ranks==0) & visible).sum()), gateScore=gate["score"],
                gateGap=gate["gap"], mrr=float(np.mean(1/ranks[ranks>0])))


def write(name, rows):
    with (ROOT/'results'/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    registry = sorted(inputs("records.json"), key=lambda r:r["id"])
    queries = inputs("queries.json")
    lookup = {r["id"]:i for i,r in enumerate(registry)}
    targets = np.array([lookup.get(q["target_id"], -1) for q in queries])
    rec = [r["text"] for r in registry]
    query = [q["text"] for q in queries]
    dense = baseline.Dense(rec, None)
    raw = np.stack([dense.scores(t) for t in query])
    cr = [broad_text(t) for t in rec]
    cq = [broad_text(t) for t in query]
    lex = baseline.Lexical(cr)
    sparse = np.stack([lex.scores(t) for t in cq])
    records, record_tokens = layer_vectors(dense, cr)
    qvec, query_tokens = layer_vectors(dense, cq)
    mean = qvec @ records.T
    # Directional token similarity: mean of each query token's best candidate token.
    matrix = np.concatenate(record_tokens)
    starts = np.cumsum([0]+[len(t) for t in record_tokens[:-1]])
    late = np.stack([np.maximum.reduceat(t @ matrix.T, starts, axis=1).mean(axis=0)
                     for t in query_tokens])
    meta = np.array([[baseline._metadata(q,r)[0] for r in registry] for q in queries])
    families = {"baseline":raw, "content":mean, "content_hybrid":.75*mean+.25*sparse,
                "late_hybrid":.5*late+.3*mean+.2*sparse, "late_content":.7*late+.3*mean,
                "raw_hybrid":.75*raw+.25*sparse}
    first = []
    for name,text_scores in families.items():
        for weight in ([.25] if name=="baseline" else [.25,.4]):
            first.append(dict(name=name,meta=weight,**compare((1-weight)*text_scores+weight*meta,targets)))
    write("dev_candidates.csv", first)

    # Refine the strongest displayed-recall option, keeping orientation words.
    gr = layer_vectors(dense,[content_text(t) for t in rec])[0]
    gq = layer_vectors(dense,[content_text(t) for t in query])[0]
    gd = gq @ gr.T
    penalty = np.zeros(meta.shape)
    for key,deduction in [("category",.22),("colour",.08)]:
        penalty += deduction*np.array([[bool(q.get(key) and r.get(key) and q[key]!=r[key])
                                        for r in registry] for q in queries])
    second = []
    for name,text_scores in [("content",mean),("guarded",gd)]:
        for scale in (0,.5,1):
            scores=np.maximum(-1,.75*text_scores+.25*meta-scale*penalty)
            second.append(dict(name=name,contradiction_weight=scale,**compare(scores,targets)))
    write("dev_candidates_round2.csv", second)


if __name__ == "__main__":
    main()
