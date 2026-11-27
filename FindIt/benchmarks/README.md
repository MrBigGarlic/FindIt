# Version comparison

`baseline_20261119.py` and `baseline_B_policies.json` preserve the previous English ranker and its fitted thresholds. Use Python 3.12 with the same pinned model files for both versions.

```sh
python benchmark_upgrade.py --timing
python benchmark_upgrade.py --replication
```

Run from the FindIt directory. The timing test measures registry indexing, uncached queries and immediate repeats on the 480-item test registry using 96 sampled reports. See results/upgrade_latency.json for the measurements. The independent same-generator replication excludes the primary, calibration and interim item profiles and IDs. Its paired synthetic counts and confidence intervals are in results/upgrade_replication.json. These experiments compare local rankers. The optional DeepSeek pilot is reported separately.
