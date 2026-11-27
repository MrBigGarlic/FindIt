"""One-question simulation on the held-out set with the existing B_fields gate."""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from evaluate import admitted
from retrieval import Retriever

ROOT = Path(__file__).resolve().parent
FIELDS = ("category", "colour", "location", "day")


def _known(value):
    return value is not None and str(value).strip() != ""


def choose_field(candidate_records, asked=()):
    """Select using top-five records alone; missing comparisons score zero.

    For each field count known, unequal unordered pairs. Divide by all possible
    pairs to obtain coverage-adjusted normalized Gini disagreement. Every field
    has the same denominator, so integer counts suffice when selecting the max.
    """
    records = list(candidate_records)[:5]
    best = None
    max_pairs = 0
    for field in FIELDS:
        if field in asked:
            continue
        known = [str(record[field]).strip().casefold() for record in records
                 if _known(record.get(field))]
        different = sum(a != b for a, b in combinations(known, 2))
        if different > max_pairs:
            best, max_pairs = field, different
    return best


def view(engine, query, gate):
    ranking = engine.rank(query, metadata=True, limit=5)
    top = ranking[0]["score"]
    gap = top - ranking[1]["score"]
    shown = admitted({"score": top, "gap": gap}, **gate)
    return {"top5": [hit["id"] for hit in ranking], "score": top,
            "gap": gap, "shown": shown}


def single_question(engine, query, registry, gate):
    # Do not pass the original structured fields, target ID or any case labels.
    partial = {"text": query["text"]}
    before = view(engine, partial, gate)
    after = before
    question = None
    answer = None
    if not before["shown"]:
        candidates = [registry[rid] for rid in before["top5"]]
        question = choose_field(candidates)
        if question and _known(query.get(question)):
            answer = query[question]
            after = view(engine, {**partial, question: answer}, gate)
    return question, answer, before, after


def smoke_test():
    examples = [{"colour":"blue","location":"A","day":1}, {"colour":"red","location":"B","day":3}]
    assert choose_field(examples) == "colour"  # tied, fixed order
    assert choose_field(examples, asked=["colour"]) == "location"
    assert choose_field([{}, {}, {}]) is None
    assert choose_field([{"day":1}, {"day":None}]) is None
    assert choose_field([{"day":2},{"day":4},{}]) == "day"

    class Mock:
        def __init__(self):
            self.inputs = []

        def rank(self, query, metadata, limit):
            self.inputs.append(query)
            return [{"id":"a","score":0.60},{"id":"b","score":0.59}]

    search = Mock()
    registry = dict(zip(["a","b"], examples))
    field, answer, before, after = single_question(search, {"text":"item","day":3,
        "target_id":"a", "case_type":"matched"}, registry, {"score":0.7,"gap":0})
    assert (field,answer) == ("colour", None) and after == before
    assert search.inputs == [{"text":"item"}]
    single_question(search, {"text":"item","colour":"blue","location":"B","day":1},
                    registry, {"score":0.7,"gap":0})
    assert search.inputs[-1] == {"text":"item","colour":"blue"}
    print("Selection, missing answer, fixed tie break and one-field masking verified.")


def run(model_dir, out):
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    records = [r for r in read_json(ROOT/"data/records.json") if r["split"] == "test"]
    queries = [q for q in read_json(ROOT/"data/queries.json") if q["split"] == "test"]
    gate = read_json(ROOT/"results/B_policies.json")["B_fields"]["score_gap"]
    registry = {r["id"]: {f:r.get(f) for f in ("id","text",*FIELDS)} for r in records}
    engine = Retriever(registry.values(),"B",model_dir)
    engine.prepare_queries([{"text":q["text"]} for q in queries])
    rows = []
    for query in queries:
        question, answer, before, after = single_question(engine,query,registry,gate)
        target = query["target_id"]
        before_correct = bool(target and before["shown"] and target in before["top5"])
        after_correct = bool(target and after["shown"] and target in after["top5"])
        rows.append({"query_id":query["id"], "target_id":target or "", "field":question or "",
                     "answer":answer if answer is not None else "",
                     "answerable":_known(answer), "before_shown":before["shown"],
                     "after_shown":after["shown"], "before_correct":before_correct,
                     "after_correct":after_correct, "before_score":before["score"],
                     "before_gap":before["gap"], "after_score":after["score"], "after_gap":after["gap"],
                     "initial_top5":" ".join(before["top5"]), "final_top5":" ".join(after["top5"])})
    known = [r for r in rows if r["target_id"]]
    absent = [r for r in rows if not r["target_id"]]
    def summary(sub):
        return {"queries":len(sub),"initial_warning":sum(not r["before_shown"] for r in sub),
                "asked":sum(bool(r["field"]) for r in sub), "answerable":sum(r["answerable"] for r in sub),
                "before_shown":sum(r["before_shown"] for r in sub),
                "after_shown":sum(r["after_shown"] for r in sub),
                "fields_asked":dict(Counter(r["field"] for r in sub if r["field"])),
                "fields_answered":dict(Counter(r["field"] for r in sub if r["answerable"]))}
    report = {"split":"test", "pool_size":len(registry), "gate":gate, "model":"B_fields",
              "all":summary(rows),"matched":summary(known),"unmatched":summary(absent),
              "initial_correct_displays":sum(r["before_correct"] for r in known),
              "final_correct_displays":sum(r["after_correct"] for r in known),
              "rescued_correct_displays":sum(r["after_correct"] and not r["before_correct"] for r in known),
              "new_incorrect_displays_on_matched":sum(r["after_shown"] and not r["before_shown"]
                                                       and not r["after_correct"] for r in known),
              "initial_false_alerts":sum(r["before_shown"] for r in absent),
              "final_false_alerts":sum(r["after_shown"] for r in absent),
              "introduced_false_alerts":sum(r["after_shown"] and not r["before_shown"] for r in absent)}
    out.mkdir(exist_ok=True, parents=True)
    (out/"clarification_summary.json").write_text(json.dumps(report, indent=2)+"\n")
    with (out/"clarification_queries.csv").open("w", newline="") as file:
        writer=csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    smoke_test()
    if not args.self_test:
        run(args.model_dir,args.out)
