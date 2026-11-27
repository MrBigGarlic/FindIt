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
    def check_payload(query, candidates):
        assert set(query) == {"text"} and len(candidates) == 5
        assert all(set(r) == {"id", "text"} for r in candidates)
        return [candidates[-1]["id"]]
    with patch("demo.review", side_effect=check_payload) as stub:
        reviewed = demo.search(request)
        check(reviewed["method"] == "D" and len(reviewed["candidates"]) == 1 and stub.call_count == 1,
              "DeepSeek adapter displays the selected record and respects text-only mode (mock).")
    with patch("demo.review", return_value=[]) as stub:
        check(demo.search(request)["status"] == "low", "An empty review produces a warning (mock).")
        check(demo.search(dict(request,browse_tentative=True))["status"] == "tentative" and stub.call_count == 1,
              "Manual browsing uses local candidates without another API call.")
    with patch("demo.review", side_effect=ReviewError("Key unavailable")):
        check(demo.search(request)["status"] == "unavailable", "An API failure is labelled explicitly (mock).")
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
