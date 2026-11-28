"""Smoke-test the same two search flows used by the browser."""
import gzip
import json
from unittest.mock import patch
from deepseek_review import ReviewError
from pathlib import Path

from demo import Demo

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print('PASS - '+message)

def main():
    root = Path(__file__).resolve().parent
    demo = Demo(root)
    example = json.loads((root/'results'/'casebook.json').read_text())[0]['query']
    from demo import FEATURES
    visible = {k:example[k] for k in FEATURES}
    check(json.loads(gzip.decompress(demo.settings_gzip)) == demo.settings(),
          'Browser settings decode correctly.')
    hit = demo.search(dict(visible, method='B', metadata=True))
    check(hit['status']=='matches' and hit['candidates'][0]['id']==example['target_id'],
          f"The semantic worked example ranks {example['target_id']} first.")
    request = dict(visible, method="D", metadata=False)
    from deepseek_review import validate_ranking
    records = sorted(demo.records)
    ids = records[-5:]
    def check_payload(query, candidates, fields):
        assert set(query) == {"text"} and fields == ("text",)
        assert [r["id"] for r in candidates] == records
        assert all(set(r) == {"id", "text"} for r in candidates)
        return ids, 1
    isolated = Demo(root, engine_type=lambda *args, **kw: (_ for _ in ()).throw(AssertionError("Local retrieval used")))
    with patch("demo.search_registry", side_effect=check_payload) as stub:
        result = isolated.search(request)
        check([c["id"] for c in result["ranked"]] == ids and
              [c["id"] for c in result["candidates"]] == ids[:1] and stub.call_count == 1,
              "Independent cloud search receives the entire text-only registry without a local engine (mock).")
    with patch("demo.search_registry", return_value=(ids, 0)):
        result = isolated.search(request)
        check(result["status"] == "low" and len(result["ranked"]) == 5 and not result["candidates"],
              "An abstention keeps the cloud model's own ranking for manual inspection.")
    for bad, count in [(ids[:3], 1), (ids[:4]+ids[:1], 1), (ids[:4]+["unknown"], 1), (ids, 6), (ids, True)]:
        try:
            validate_ranking({"ranked_ids":bad,"show_count":count}, list(demo.records.values()))
        except ValueError:
            continue
        raise AssertionError("Invalid ranking accepted")
    with patch("demo.search_registry", side_effect=ReviewError("Key unavailable")):
        check(isolated.search(request)["status"] == "unavailable", "API errors are separate from abstentions.")
    query = dict(text='a box for my packed meal', method='A', metadata=False)
    first = demo.search(query)
    check(first['status']=='low' and not first['candidates'],
          'A generic keyword query produces a warning.')
    manual = demo.search(dict(query, browse_tentative=True))
    check(manual['status']=='tentative' and len(manual['candidates'])==5
          and manual['score']==first['score'] and manual['gap']==first['gap'],
          'Manual browsing shows five tentative records with unchanged scores.')
    check(demo.search(query)['status']=='low','A new search returns to automatic confidence checking.')

if __name__=='__main__':
    main()
