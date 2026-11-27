# One-question pilot

A person starting a search may supply only a description. We simulated that starting point by masking every structured query field. Only the actual query text was available on the first attempt. The held-out set contains 576 linked queries and 144 queries for absent items, all synthetic and written in English. Both attempts used the same 480-record registry and the main experiment’s calibrated B_fields gate (top score ≥ 0.73 and top-two gap ≥ 0.04).

## When and what to ask

A first-pass warning triggers at most one question. The selector sees only the five highest-scoring found records. For each eligible field it divides the number of unordered candidate pairs with two known, unequal field values by the number of all candidate pairs. With five candidates there are ten pairs. This is a coverage-adjusted, sample-normalized Gini disagreement. Candidate pairs with an unknown value contribute zero. The field with the largest positive value wins. Ties follow category, colour, location, day. No positive value means no question. Day values are distinct if their recorded dates differ. The ranker itself separately gives partial credit for nearby dates.

Only after selection does the simulator look up the query’s recorded value for that field. An absent value leaves the warning in place. An available value triggers one reranking of the full registry using text and that single field. Target IDs enter only in scoring the output. Initial displays pass through untouched.

## Results

| Synthetic held-out outcome | First pass | After one possible question |
|---|---:|---:|
| Correct displayed top-five list, linked queries | 53/576 | 79/576 |
| Displayed list for an absent item | 3/144 | 4/144 |
| Displayed list missing a present item | 6/576 | 8/576 |

The simulation asked 658 questions and obtained a recorded answer in 389 cases. There were 26 additional correct displays, two additional incorrect displays for present items and one additional absent-item alert.

This experiment tests the effect of selectively revealing one missing field at a fixed operating point. It estimates neither the real willingness to answer nor the time and effort of the interaction. The question rule favours fields with many distinct values, especially day, and does not model how reliably a person remembers them. The primary experiment starts with all *available* metadata and has a different starting condition. A future voluntary user test could compare this rule with a fixed generic question and measure completion time and correct choice.

## Reproduce

Install the dependencies and pinned weights as described in MODEL.md and rebuild the semantic policy with gate_fit.py and evaluate.py --method B if it is missing.

```sh
python clarify.py --self-test
python clarify.py --model-dir "$FINDIT_MODEL_DIR"
```

clarification_queries.csv contains the chosen question, recorded answer if present, shortlist, gate inputs and final outcome for each query. clarification_summary.json contains counts for both linked and absent items. The included checks cover fixed-order tie breaking, all-missing fields, missing answers and single-field access.
