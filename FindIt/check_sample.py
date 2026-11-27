"""Read-only audit for the released synthetic FindIt benchmark.

Run python3 -B check_sample.py from the project directory. Its knowledge of the
generator's English phrase banks is used for auditing, never for ranking.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
from data import build_data as spec

ROOT = Path(__file__).resolve().parent
PUBLIC = ("text", "category", "colour", "location", "day")

def read(filename):
    return json.loads((ROOT / "data" / filename).read_text(encoding="utf-8"))

def extract_id(text, phrases, metadata=False):
    # Canonical English category/colour metadata is not always used in free text.
    hits = [i for i, row in enumerate(phrases)
            if any(expr.casefold() in text.casefold() for expr in row[1 if metadata else 0:])]
    if len(hits) > 1:
        raise ValueError(f"Multiple signature matches in {text!r}: {hits}")
    return hits[0] if hits else None

def signature(row):
    cats = spec.CATEGORIES + spec.RARE
    text = row["text"]
    category = extract_id(text, cats, True)
    assert category is not None
    # A white tape strip can appear on an object of any colour. Match only
    # colour phrases directly preceding the category name in our grammar.
    phrase = text.casefold()
    colours = [i for i, c in enumerate(spec.COLOURS)
               if any((token + sep + name).casefold() in phrase
                      for token in c[1:] for sep in (" ", "") for name in cats[category][1:])]
    assert len(colours) <= 1
    colour = colours[0] if colours else None
    assert row["category"] is None or row["category"] == cats[category][0]
    if row["colour"] is not None:
        ci = [c[0] for c in spec.COLOURS].index(row["colour"])
        assert colour is None or colour == ci
        colour = ci
    mark = extract_id(text, spec.MARKS + spec.EXTRA_MARKS)
    wear = extract_id(text, spec.WEAR + spec.EXTRA_WEAR)
    assert mark is not None or wear is not None
    return (category, colour, mark, wear)

def compatible(left, right):
    return all(a is None or b is None or a == b for a,b in zip(left,right))

def duplicates(rows, fields):
    counts = Counter(tuple(row[f] for f in fields) for row in rows)
    return sum(v - 1 for v in counts.values() if v > 1)

def audit():
    records = read("records.json")
    queries = read("queries.json")
    spec.validate(records, queries)
    by_id = {r["id"]:r for r in records}
    signatures = {r["id"]:signature(r) for r in records}
    pools = defaultdict(list)
    for record in records:
        pools[record["split"]].append(record)
    all_stats = {}
    for split in ("dev","test"):
        pool = pools[split]
        reports = [q for q in queries if q["split"] == split]
        stats = Counter(query_count=len(reports),record_count=len(pool),
                        repeated_registry_text=duplicates(pool,("text",)),
                        repeated_query_text=duplicates(reports,("text",)),
                        repeated_registry_full_input=duplicates(pool,PUBLIC),
                        repeated_query_full_input=duplicates(reports,PUBLIC))
        for query in reports:
            sig = signature(query)
            possibles = [r for r in pool if compatible(sig,signatures[r["id"]])]
            target = query["target_id"]
            if target:
                stats["matched"] += 1
                assert target in {r["id"] for r in possibles}
                found = by_id[target]
                if query["location"] and found["location"]:
                    stats["known_location_pairs"] += 1
                    stats["location_disagreements"] += (query["location"] != found["location"])
                if query["day"] is not None and found["day"] is not None:
                    stats["known_day_pairs"] += 1
                    assert abs(query["day"] - found["day"]) <= 1
                    stats["day_disagreements"] += (query["day"] != found["day"])
                stats["matched_with_compatible_rival"] += len(possibles)>1
            else:
                stats["unmatched"] += 1
                stats["unmatched_with_compatible_record"] += bool(possibles)
                # A strict witness: every visible item clue is explicitly
                # supported and every given location/day matches exactly.
                witnesses = [r for r in possibles
                             if all(a is None or a == b for a,b in zip(sig,signatures[r["id"]]))
                             and all(query[k] is None or query[k] == r[k] for k in ("location","day"))]
                stats["unmatched_with_full_corroboration"] += bool(witnesses)
            # Stronger indistinguishability witness: two candidates have the
            # same category, colour, sticker, wear, recorded location and day
            # after resolving phrase-bank synonyms, and one is the true target.
            if target:
                winning_signature = (signatures[target],found["location"],found["day"])
                equivalent = [r for r in possibles if r["id"] != target and
                              (signatures[r["id"]],r["location"],r["day"]) == winning_signature]
                stats["matched_with_semantically_identical_rival"] += bool(equivalent)
        all_stats[split] = dict(stats)
    for name,rows in (("registry",records),("queries",queries)):
        a = {r["text"] for r in rows if r["split"] == "dev"}
        b = {r["text"] for r in rows if r["split"] == "test"}
        all_stats[f"{name}_identical_text_overlapping_splits"] = len(a & b)
    return all_stats

if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
