"""Build the public, synthetic FindIt benchmark. Uses only the Python standard library.

Run python3 data/build_data.py from any directory to reproduce the JSON files.
Every sentence is assembled from the phrase banks below; no human cases are used.
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 234002
# Category and colour rows begin with a structured metadata key. Each phrase bank
# supplies two finder/owner vocabulary pairs for the same underlying attribute.
CATEGORIES = [
    ('earbuds', 'earphone charging case', 'case for my wireless buds', 'earbud case', 'wireless earbud holder'),
    ('bottle', 'water bottle', 'reusable drinks flask', 'drinking flask', 'refillable water flask'),
    ('umbrella', 'folding umbrella', 'compact rain brolly', 'travel umbrella', 'small rain umbrella'),
    ('notebook', 'spiral notebook', 'pad with ring binding', 'ring-bound notebook', 'spiral-bound writing pad'),
    ('power bank', 'portable charger', 'spare battery pack', 'power bank', 'external phone battery'),
    ('pencil case', 'pen pouch', 'zip case for stationery', 'pencil pouch', 'zipped pencil bag'),
    ('glasses case', 'spectacle case', 'hard box for my glasses', 'eyeglass holder', 'case for my spectacles'),
    ('lunch box', 'lunch container', 'box for my packed meal', 'lunch box', 'container for my lunch'),
    ('mouse', 'wireless mouse', 'cordless computer mouse', 'computer mouse', 'wireless computer mouse'),
    ('tablet cover', 'tablet sleeve', 'slipcase for a tablet', 'protective tablet case', 'cover for my tablet'),
]
RARE = [
    ('cap', 'baseball cap', 'peaked hat', 'sports cap', 'hat with a brim'),
    ('folder', 'document folder', 'wallet for lecture sheets', 'paper folder', 'file for my lecture notes'),
    ('calculator', 'pocket calculator', 'small maths calculator', 'handheld calculator', 'calculator for my maths class'),
]
COLOURS = [
    ('black', 'black', 'black', 'black', 'black'),
    ('blue', 'navy blue', 'dark blue', 'deep blue', 'navy'),
    ('red', 'red', 'red', 'red', 'red'),
    ('green', 'forest green', 'dark green', 'green', 'green'),
    ('grey', 'grey', 'gray', 'slate grey', 'slate gray'),
    ('white', 'white', 'white', 'white', 'white'),
]
MARKS = [
    ('star decal', 'star-shaped sticker', 'sticker of a star', 'five-point star sticker'),
    ('leaf sticker', 'little leaf decal', 'decal of a leaf', 'leaf-shaped sticker'),
    ('moon sticker', 'crescent-shaped decal', 'crescent moon decal', 'little moon sticker'),
    ('cat sticker', 'kitten decal', 'cat-shaped decal', 'sticker of a kitten'),
    ('flower decal', 'daisy sticker', 'floral sticker', 'sticker with a flower'),
    ('wave sticker', 'wave-shaped decal', 'wave-shaped sticker', 'ocean wave decal'),
    ('cloud decal', 'cloud-shaped sticker', 'sticker of a cloud', 'small cloud sticker'),
    ('fish sticker', 'fish-shaped decal', 'decal of a fish', 'little fish sticker'),
    ('bicycle decal', 'bike sticker', 'bike decal', 'small bicycle sticker'),
    ('heart sticker', 'heart-shaped decal', 'heart-shaped sticker', 'little heart decal'),
]
WEAR = [
    ('paired dots of ink', 'two pen dots', 'two blue ink spots', 'pair of ink spots'),
    ('long diagonal scratch', 'long slanting scrape', 'slanted scratch', 'long diagonal scuff'),
    ('white tape strip', 'strip of white adhesive tape', 'strip of white tape', 'white adhesive strip'),
    ('rubbed corner', 'worn patch at one corner', 'scuffed corner', 'wear on one corner'),
    ('remains of a price tag', 'partly peeled price label', 'torn price sticker', 'old price tag residue'),
    ('pink paint speck', 'tiny spot of pink paint', 'fleck of pink paint', 'tiny pink paint mark'),
    ('zigzag pen line', 'zigzag drawn in ink', 'zigzag in ink', 'jagged pen mark'),
    ('silver tape patch', 'small piece of silver tape', 'piece of silver tape', 'silver adhesive patch'),
    ('three short lines', 'three little parallel strokes', 'three parallel marks', 'three small strokes'),
    ('faded circular stain', 'faint ring mark', 'pale ring stain', 'faded round mark'),
]
PLACES = {
    "library": ["library entrance", "quiet floor", "study cubicles", "reading room"],
    "teaching": ["lecture hall", "seminar room", "computer lab", "teaching lobby"],
    "sports": ["sports hall", "changing area", "courtside seating", "fitness room"],
}
# Three English registers keep item identity and random sampling independent of
# differences between a terse intake entry and the language of an owner.
STYLES = ("everyday", "desk", "short")
FOUND = {
    "everyday": ["Found {article} {item}. Visible details: {clues}.", "Handed in: {item}; {clues}.", "{Item} picked up. Details: {clues}."],
    "desk": ["Front desk entry: {item}. Identifying marks: {clues}.", "Received: {item}. Details recorded at intake: {clues}.", "A finder brought in {article} {item}. Marks: {clues}."],
    "short": ["Found: {item}. Marks: {clues}.", "Item at counter: {item}. Details: {clues}."],
}
LOST = {
    "everyday": ["Looking for my {item}. Distinctive marks: {clues}.", "Has anyone seen {article} {item} with {clues}?", "I lost my {item}. I can identify it by these marks: {clues}."],
    "desk": ["I would like to report a missing item: {item}. Details: {clues}.", "Please check for my {item}. Identifying marks: {clues}.", "Missing property report: {item}. Visible marks: {clues}."],
    "short": ["Missing: {item}. Look for {clues}.", "Mislaid my {item}. Details: {clues}."],
}
HELD_OUT = {
    "everyday": ["I am trying to track down my {item}. Distinguishing marks: {clues}."],
    "desk": ["Could you check the returns desk for my {item}? Identifying details: {clues}."],
    "short": ["Still missing: {item}. Identifiable by {clues}."],
}

def maybe(rng, value, missing_probability):
    return None if rng.random() < missing_probability else value

def make_text(rng, cat, colour, mark, wear, style, owner, special=False):
    has_colour = rng.random() < (0.67 if owner else 0.88)
    i = (2 if owner else 1) + (2 if style == "desk" else 0)
    item = ((colour[i] + " ") if has_colour else "") + cat[i]
    clues = [mark[i-1], wear[i-1]]
    rng.shuffle(clues)
    if rng.random() < (0.36 if owner else 0.13):
        clues = clues[:1]
    frames = HELD_OUT if special else (LOST if owner else FOUND)
    article = "an" if item[0].lower() in "aeiou" else "a"
    return rng.choice(frames[style]).format(item=item, Item=item[0].upper()+item[1:],
                                           article=article, clues=" and ".join(clues))

def random_id(rng, prefix, used):
    while True:
        value = f"{prefix}-{rng.randrange(0x10000000):07X}"
        if value not in used:
            used.add(value)
            return value

def fingerprint(p):
    return (p["cat"][0], p["colour_row"][0], p["mark"], p["wear"])

EXTRA_MARKS = [
    ('owl sticker', 'decal of an owl', 'owl-shaped sticker', 'little owl decal'),
    ('sailboat decal', 'sticker of a sailboat', 'sailboat sticker', 'little sailboat decal'),
    ('orange ribbon', 'short orange bow', 'orange bow', 'small orange ribbon'),
    ('rocket sticker', 'rocket-shaped decal', 'decal of a rocket', 'small rocket sticker'),
]
EXTRA_WEAR = [
    ('split seam', 'stitching coming apart', 'open seam', 'loose seam stitches'),
    ('copper paint streak', 'line of copper paint', 'copper paint line', 'copper-coloured streak'),
    ('crossed pencil marks', 'two crossing pencil lines', 'pencil cross', 'cross in pencil'),
    ('oval dent', 'oval-shaped dent', 'elliptical dent', 'small oval depression'),
]

def cohort(seed, *, blocked_profiles=(), blocked_ids=(), collected_profiles=None, expanded=False):
    """Generate one cohort, optionally excluding earlier simulated object identities."""
    rng = random.Random(SEED if seed is None else seed)
    marks_bank = MARKS + EXTRA_MARKS if expanded else MARKS
    wear_bank = WEAR + EXTRA_WEAR if expanded else WEAR
    id_set, occupied = set(blocked_ids), set(blocked_profiles)
    records, queries = [], []
    banks = {"dev": [], "test": []}
    for split, scenarios in [("dev", ["library","teaching"]), ("test", list(PLACES))]:
        for setting in scenarios:
            for _ in range(15 if split == "dev" else 20):
                cat, colour = rng.choice(CATEGORIES), rng.choice(COLOURS)
                location, day, common_mark = rng.choice(PLACES[setting]), rng.randint(1,14), rng.choice(marks_bank)
                if blocked_profiles:
                    # The first two objects must share a sticker with two unused wear variants.
                    marks = [mark for mark in marks_bank if sum(
                        (cat[0], colour[0], mark, wear) not in occupied for wear in wear_bank
                    ) >= 2]
                    if not marks:
                        raise ValueError("Too many profiles excluded for this category/colour.")
                    if common_mark not in marks:
                        common_mark = rng.choice(marks)
                for pos in range(4):
                    # The first two items share their colour, category, place,
                    # day and sticker. Their wear marks distinguish them.
                    while True:
                        obj = dict(cat=cat, colour_row=colour, location=location, day=day,
                                   mark=common_mark if pos < 2 else rng.choice(marks_bank),
                                   wear=rng.choice(wear_bank), scenario=setting, split=split)
                        if fingerprint(obj) not in occupied:
                            occupied.add(fingerprint(obj))
                            break
                    style = rng.choice(["everyday", "everyday", "desk", "desk", "short"])
                    obj["record_id"] = random_id(rng, "F", id_set)
                    banks[split].append(obj)
                    records.append(dict(id=obj["record_id"], split=split, scenario=setting, language="en", wording_style=style,
                                text=make_text(rng, cat, colour, obj["mark"], obj["wear"], style, False),
                                category=maybe(rng,cat[0],0.05), colour=maybe(rng,colour[0],0.10),
                                location=maybe(rng,location,0.08), day=maybe(rng,day,0.05)))

    def add_query(obj, style, target, kind, special):
        location = obj["location"]
        if rng.random() < 0.18:
            location = rng.choice([p for p in PLACES[obj["scenario"]] if p != location])
        fuzzy_day = obj["day"] + rng.choice([-1,0,0,0,1])
        cat, colour = obj["cat"], obj["colour_row"]
        queries.append(dict(id=random_id(rng, "Q", id_set), split=obj["split"], scenario=obj["scenario"],
                         language="en", wording_style=style, text=make_text(rng, cat, colour, obj["mark"], obj["wear"],style,True,special),
                         category=maybe(rng,cat[0],0.32), colour=maybe(rng,colour[0],0.45),
                         location=maybe(rng,location,0.35), day=maybe(rng,fuzzy_day,0.42),
                         target_id=target, case_type=kind, reserved_template=special))
    for split, pool in banks.items():
        for setting in sorted({p["scenario"] for p in pool}):
            here = [p for p in pool if p["scenario"] == setting]
            n_known = 24 if split=="dev" else 48
            n_unknown = 12 if split=="dev" else 24
            for i,obj in enumerate(rng.sample(here,n_known)):
                for k in range(2):
                    special = split == "test" and rng.random() < 0.5
                    add_query(obj,STYLES[(i+k)%3],obj["record_id"],"matched",special)
            for i in range(n_unknown):
                obj = rng.choice(here).copy()
                kind = "unmatched_near" if i%3 != 2 else "unmatched_novel_category"
                if kind == "unmatched_novel_category":
                    obj["cat"] = rng.choice(RARE)
                # Choose an absent combination after both pools are frozen.
                while True:
                    obj["mark"], obj["wear"] = rng.choice(marks_bank), rng.choice(wear_bank)
                    if fingerprint(obj) not in occupied:
                        occupied.add(fingerprint(obj))
                        break
                special = split == "test" and rng.random() < 0.5
                # Rotate by block so near/novel is not confounded with wording style.
                add_query(obj,STYLES[(i+i//3)%3],None,kind,special)
    rng.shuffle(records)
    rng.shuffle(queries)
    if collected_profiles is not None:
        collected_profiles.update(occupied.difference(blocked_profiles))
    return records, queries

def generate(seed=None, *, blocked_profiles=(), blocked_ids=(), collected_profiles=None):
    """Append a disjoint second cohort, retaining the original release as the first cohort."""
    seed = SEED if seed is None else seed
    profiles, ids = set(blocked_profiles), set(blocked_ids)
    result = ([], [])
    for index, cohort_seed in enumerate((seed, seed + 1_000_000)):
        fresh = set()
        batch = cohort(cohort_seed, blocked_profiles=profiles, blocked_ids=ids,
                       collected_profiles=fresh, expanded=index == 1 or seed != SEED)
        profiles.update(fresh)
        if collected_profiles is not None:
            collected_profiles.update(fresh)
        for dest, rows in zip(result, batch):
            ids.update(row["id"] for row in rows)
            dest.extend(rows)
    return result

def validate(records, queries):
    index = {r["id"]:r for r in records}
    assert len(index) == len(records) == 720
    assert len({q["id"] for q in queries}) == len(queries) == 960
    assert set(index).isdisjoint(q["id"] for q in queries)
    assert set(r["scenario"] for r in records if r["split"]=="dev") == {"library","teaching"}
    fields = ("text", "category", "colour", "location", "day")
    import re
    for entry in records + queries:
        assert entry["text"] and all(not re.search(r"[QF]-[A-F0-9]{7}",str(entry[f])) for f in fields)
    target_counts = Counter()
    for q in queries:
        gt = q["target_id"]
        if gt is None:
            assert q["case_type"].startswith("unmatched_")
        else:
            assert q["split"] == index[gt]["split"] and q["scenario"] == index[gt]["scenario"]
            target_counts[gt]+=1
        assert q["split"]=="test" or not q["reserved_template"]
    assert set(target_counts.values()) == {2}
    for split, n_r, n_match, n_unknown in [("dev",240,192,48),("test",480,576,144)]:
        rq=[r for r in records if r["split"]==split]
        qq=[r for r in queries if r["split"]==split]
        assert len(rq)==n_r and sum(q["target_id"] is not None for q in qq)==n_match
        assert sum(q["target_id"] is None for q in qq)==n_unknown
        assert {q["language"] for q in rq + qq} == {"en"}
        assert all(q["text"].isascii() for q in rq + qq)
        assert set(Counter(q["wording_style"] for q in qq).values()) == {len(qq)//3}

if __name__ == "__main__":
    records, queries = generate()
    validate(records, queries)
    for name, rows in [("records",records),("queries",queries)]:
        content = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (ROOT / f"{name}.json").write_bytes(content)
        print(name, len(rows), hashlib.sha256(content).hexdigest())
