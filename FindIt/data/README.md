# FindIt synthetic benchmark

`records.json` is the found-item registry. `queries.json` contains lost-item reports and their evaluation labels. Both files are UTF-8 JSON arrays. Run `python3 data/build_data.py` from the project directory to regenerate them. The generator fixes the seed at 234002 and validates the split, query counts and labels before writing. Data were built for this experiment from fictional item attributes and English phrase banks. They contain no volunteered cases, photographs or identifiers for real people.

| Split | Registry | Known-match reports | Unmatched reports | Distinct queried registry items | Settings |
| --- | ---: | ---: | ---: | ---: | --- |
| Development | 240 | 192 | 48 | 96 | Library, teaching |
| Test | 480 | 576 | 144 | 288 | Library, teaching, sports |

Each setting contributes 120 development queries or 240 test queries. All free text is English. Each split has equal numbers of everyday, desk-style and short reports. The three styles vary stock phrasing. Finder and owner vocabulary can differ, for example “bicycle decal” and “bike sticker”. Two queries describe each selected registry item. Any confidence interval for matched-report metrics should account for this pairing, e.g. by sampling target IDs with replacement.

## Fields and evaluation

All records have an opaque ID and split. The ranker can consume `text`, `category`, `colour`, `location` and `day`. Structured fields use canonical English strings and integer day offsets from a fictitious start date. A missing value is JSON null. The structured location may be approximate, and dates may differ by one day on a matched pair. Finders and owners can leave different clues out of the description. Some entries omit the colour from the prose or include only one identifying mark. Registry IDs are assigned independently of the query IDs.

`target_id` is the sole relevant found-item ID, or null if the described object is absent. `case_type` distinguishes `matched`, `unmatched_near` and `unmatched_novel_category`. Wording style, language (always en), setting (`scenario`), reserved test wording (`reserved_template`), case type and target ID are evaluation annotations. Select all candidate records in the query's split, across locations and scenarios. Score candidates without using the annotations. Tune ranking on development data. Fit semantic display thresholds on the separate calibration registries described in MODEL.md.

The underlying object has a category, colour, sticker and wear mark. The generator prevents reuse of this exact attribute tuple across both registries. It chooses split-specific items before writing query variants. Within a four-item group, candidate records share category, colour, location and day. The first two also share their sticker. For absent near-miss cases, an unregistered combination of sticker and wear is attached to an existing base category/colour/location/day. Test includes 96 such reports and 48 reports from categories absent from the registry. No-match status describes the underlying object. When one clue is omitted the visible evidence may be genuinely ambiguous.

## Scope

Sports and 376 test queries with reserved sentence frames measure changes relative to the original ranking development sample. The additional semantic threshold calibration registries include both. All settings use related vocabulary, the same item-generation procedure, and the same hypothetical university. Performance across them cannot demonstrate accuracy at another campus or establish usability for students and staff. Repeated templates, a single correct item per matched query, synthetic missingness and generated near-misses simplify real intake. Transfer to voluntary, de-identified human reports requires a separate evaluation.

## Independent checks of the published JSON

Run `python3 -B check_sample.py` from the project directory. The audit decodes the English phrase banks for validation only. It checks every recorded and queried category/colour description against any supplied structured value, every known-match split and all observed date differences. In test, 123/315 paired dates and 64/333 paired locations differed when the field was present on both sides. The expanded release retains all original records and queries and adds a separately seeded cohort with new IDs, identifying profiles and additional descriptions of stickers and wear.

No complete query input or registry input repeats within a split. No query text or registry text repeats across development and test. In test, 230/576 linked reports had a rival with compatible observed intrinsic clues and 37/144 absent reports had a compatible registry candidate. For 10 absent reports a candidate supported every stated clue and agreed with the available location and day.
