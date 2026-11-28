# Local search setup

Use Python 3.12 and a virtual environment. Method A needs NumPy. Method B additionally needs ONNX Runtime, the tokenizer package, and a one-time model download. Keywords and MiniLM run locally. DeepSeek mode sends the fictional query and the complete synthetic test registry to the provider.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python setup_model.py
python setup_model.py --verify-only
```

The default model directory is `~/.cache/findit-minilm`. Set `FINDIT_MODEL_DIR` to use another persistent local directory. If the original model host is inaccessible, the optional `python setup_model.py --mirror hf-mirror.com` downloads the same revision and checks the same SHA-256 digests. Python must trust the CA used for its HTTPS connection.

## Implementation

- A fits inverse document frequencies on the current set of found reports. It computes cosine similarity using English word tokens and padded character trigrams. Counts use log term frequency. Unseen query terms drop out.
- B uses the frozen quantized ONNX export at revision `2c4055b12046f11709e9df2c122e59ffbdc2f900`. It computes a 384-dimensional vector with attention-mask mean pooling and L2 normalization. The tokenizer includes special tokens and truncates at 128 tokens. Each text is encoded separately to prevent dynamic quantization from depending on which other texts occupy the same batch. English query and record text use the same normalization. Unicode and letter case are standardized, and routine words such as “looking for” and “front desk entry” are removed. Descriptions containing only routine wording fall back to the complete input. Each found record is encoded once at index creation, or loaded from a verified compatible packaged index.
- Both methods take the same optional metadata. Category, colour and location score 1 for agreement and 0 for disagreement. Day compatibility is `max(0, 1 - |day difference| / 2)`. Each missing field contributes 0.5. The base score is 0.75 × text cosine + 0.25 × mean field compatibility. Method B subtracts 0.22 when two supplied categories disagree and 0.08 when two supplied colours disagree, with a floor of −1. Missing values incur neither deduction. In text-only mode the score is the text cosine. Uncertain or mislabeled fields can reduce recall. Ties use ascending registry ID. Scores express ordering, not probabilities.
- A live registry keeps the most recent 64 text score vectors in memory. Editing colour, category, location or day reuses the text scores and recomputes field comparisons. Numeric arrays score the whole registry before the search constructs evidence for the returned records.
- Numeric thresholds and margin rules belong to the evaluation and demo. Retriever itself returns a ranking with observed field comparisons.
- The encoder and its tokenizer are installed separately. Neither belongs in the submission ZIP.

Model cards: [original model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) and [ONNX export and pinned revision](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/tree/2c4055b12046f11709e9df2c122e59ffbdc2f900).

## Ranking and display-rule selection

The expanded development partition contains 240 records and 240 reports. The ranker retains the frozen encoder and existing metadata weights. Development comparisons are in results/dev_candidates*.csv. The English expansion retains the original items and appends a disjoint synthetic cohort.

Four separate calibration pools each contain 480 registry records and 720 reports. Each is disjoint in item IDs and simulated identifying profiles from the main data and the other calibration pools. Across the four pools there are 2,304 known queries and 576 absent queries. The display gate maximizes correct displays subject to at most 6% false alerts overall and 10% per pool. The new MiniLM score/gap settings are 0.73/0.04 with structured fields and 0.78/0.04 for text only. The lexical thresholds are estimated separately on development queries.

## Independent DeepSeek retrieval

DeepSeek Flash receives the same test registry as MiniLM. All 480 records are ordered by opaque registry ID and represented with short row numbers. The server sends the selected fields, without target labels, local ranks or model scores. In text-only mode it sends only the descriptions and row numbers. The API returns five ranked rows and how many leading records have enough support for automatic display. The server validates count, uniqueness and range, then maps rows back to registry IDs. Tentative browsing reuses that model’s own response.

Use **Compare MiniLM and DeepSeek** to issue one local search and one paid API search for identical inputs. The results show rank, display decision and elapsed browser time. A provider failure appears separately from an abstention. For a repeatable comparison, run `python compare_deepseek.py`. It uses a fixed sample of 16 synthetic queries. Save logs before starting another run to retain separate measurements.

The backend reads DEEPSEEK_API_KEY or the local file ~/.config/findit/deepseek.env. On macOS, Configure_DeepSeek.command opens that file in TextEdit. Configuration is outside the project. See results/independent_pilot.json for the full-registry paired run and results/deepseek_pilot.json for the historical five-candidate reranking experiment.
