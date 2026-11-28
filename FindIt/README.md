# FindIt — GE2340 Group 2 implementation

The local prototype searches a synthetic campus lost-and-found registry. A user can enter an English lost-item report and optionally supply category, colour, location and day. A search either displays up to five records with their field evidence or asks for more information when its evidence is weak. After a warning, **Browse tentative matches** lets a user inspect the leading five records manually.

## Run

On the prepared Mac, open the Start_FindIt.command launcher one folder above this directory. Open **Browse example reports**, choose #307 and press **Use this report**. Click **Compare MiniLM and DeepSeek** for two independent rankings. Each column marks automatically displayed and tentative records. Keywords is available as the local baseline. On another machine, use Python 3.12 and follow MODEL.md to install requirements and the pinned weights. Start the interface with:

```sh
python demo.py --open
```

Use Ctrl-C in Terminal to stop. Keywords and MiniLM run locally. The optional DeepSeek Flash mode ranks the full synthetic registry through the provider API. A comparison makes one paid API request. Use synthetic descriptions only. Configure the private key by opening Configure_DeepSeek.command, entering the value after DEEPSEEK_API_KEY= and saving. The server rereads the file on each API search. On other systems set DEEPSEEK_API_KEY in the server environment.

## Reproduce the experiments

From this directory, in your configured Python environment:

```sh
python data/build_data.py
python check_sample.py
python setup_model.py --verify-only
python gate_fit.py
python evaluate.py --method A
python evaluate.py --method B
python clarify.py --self-test
python clarify.py
# Optional: install matplotlib for the figure, then rebuild the tables and PNG.
python -m pip install matplotlib
python summarize.py
```

Set FINDIT_MODEL_DIR to your model directory if different from the default. Outputs go into results/. Regenerating the benchmark re-creates the fixed-seed synthetic records. Timing varies by machine. Per-query logs are sufficient to recalculate every main count.

## Evidence and interpretation

- **test_overview.csv** gives the four held-out ranking configurations and the score-plus-gap warning policy. **A_summary.csv** and **B_summary.csv** also give development results and score-only comparisons.
- **test_breakdown.csv** gives counts by setting, unmatched type and wording. The original ranking development pool excludes sports; the separate calibration pools include sports. All three settings share one generator.
- **casebook.json** holds recorded examples of an English retrieval example, a withheld true match, an alert for an absent item, and a missed item. Examples use the first eligible opaque query ID in ascending order. Real descriptions from people have not been collected.
- **retrieval_results.png**, **paired_difference.json** and **clarification_summary.json** collect the chart, the item-cluster bootstrap estimate and the single-question pilot. **field_kit/** contains empty forms for a later independent study.

## Metric definitions

The test registry has 480 synthetic items. Raw Recall@5 measures whether each linked query's target is among the five leading candidates. Displayed Recall@5 additionally requires the system to present the correct target. The false-alert rate counts automatic displays for absent queries. The test comprises 576 linked reports (two per target) and 144 absent reports. Local evaluation timings exclude startup, rendering and network requests. Calibration and development are separate from held-out scoring.

With fields enabled, local Keywords ranks 441/576 known targets in the top five and displays 267/576. It shows candidates on 40/144 absent queries. MiniLM ranks 500/576 in the top five and displays 151/576, with 6/144 absent queries showing a shortlist. The original held-out examples form half of the expanded benchmark.

On a fixed pilot of 12 known-item and 4 absent-item queries, both methods independently searched all 480 records with the same fields. MiniLM ranked the target in its first five on 12/12 known cases and displayed it on 5/12. DeepSeek ranked it on 11/12 and displayed it on 9/12. False alerts were 1/4 for MiniLM and 3/4 for DeepSeek. Median request times with a warm local index were 0.0034 s and 0.8601 s respectively, including network time for DeepSeek. An initial run with opaque ID strings stopped on its fourth API response after a format validation failure. We switched to integer row references and reran the full panel. All 16 final responses passed validation. The pilot supports descriptive comparisons only. See **results/independent_pilot.json** for all query IDs, both rankings, displays and timings. The earlier **results/deepseek_pilot.json** records the historical shortlist reranker.

Run `python compare_deepseek.py` for a new 16-call paired run, or `python quick_check.py` for an offline smoke test.

Rebuild the candidate index with `python registry_index.py`. For local timing and the same-generator replication, use `python benchmark_upgrade.py --timing --replication`. The earlier development snapshots upgrade_accuracy.json, upgrade_interim.json, additional_english_queries.json and worked_example.json predate the expansion. The two screenshots in results/ show the current browser interface.
