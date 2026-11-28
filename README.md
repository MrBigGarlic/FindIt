# FindIt

FindIt helps students and campus staff search a lost-and-found registry when the owner and finder describe the same object differently. Compare local keyword search, a frozen MiniLM sentence encoder and independent DeepSeek Flash retrieval on an English synthetic dataset.

## Run locally

From the repository root, use Python 3.12 to install the dependencies and download the pinned encoder.

```sh
cd FindIt
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python setup_model.py
python demo.py --open
```

Expand **Browse example reports**, select **307**, click **Use this report**, then click **Compare MiniLM and DeepSeek** to see both rankings for the same report. Keywords and MiniLM run locally. For DeepSeek, supply your own API key using the macOS launcher `Configure_DeepSeek.command` in the repository root or the server environment variable `DEEPSEEK_API_KEY`. This mode sends the fictional report and the full held-out synthetic registry to the provider.

**Recording the demo?** Follow the [12-minute walkthrough](FindIt/DEMO.md) for examples 307 and 671, presenter handoffs and the saved results.

## Experiments

The release includes 720 synthetic found-item records and 960 lost-item queries across development and test. On the 480-record test registry, MiniLM placed the correct item in the first five for 500 of 576 known-item queries. The keyword baseline did so for 441. The API comparison covers a separate 16-query pilot drawn from the test set.

- [Implementation and reproduction guide](FindIt/README.md)
- [Model setup](FindIt/MODEL.md) and [data design](FindIt/data/README.md)
- [Full local test results](FindIt/results/test_overview.csv) and [paired DeepSeek pilot](FindIt/results/independent_pilot.json)

![Local FindIt search with candidate records](FindIt/results/demo_match.png)
