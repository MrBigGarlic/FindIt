# FindIt live demonstration

Two people can describe a single item in different words. FindIt compares each lost report with 480 synthetic found records. MiniLM searches locally. DeepSeek Flash independently searches the full registry through the API. Both receive the same query and enabled item details.

## Prepare the browser

1. Start the application using the instructions in the [project README](../README.md#run-locally). Configure your own DeepSeek key before recording. Keep the server running.
2. Open **Browse example reports** in the first tab, select **307**, then click **Use this report**. Leave **Use available item details** enabled. Colour should be red. Category, location and day should be blank.
3. Open the same local address in a second tab and load **671**. Category should be earbuds and day should be 11. Colour and location should be blank.
4. Return to the first tab. One presenter should share the slides and browser throughout. Before recording, check that all three presenters can be seen and heard.

## Recording schedule

| Time | Presenter | Slide or screen | Action |
|---|---|---|---|
| 00:00–01:22 | 1 | 1–2 | Introduce the team and the campus problem. Explain who searches for the item and who registers it. |
| 01:22–02:23 | 1 | 3 | Point to the two distinguishing marks on the bottle in the owner's and finder's descriptions. |
| 02:23–04:00 | 1 | 4 | Explain the held-out registry of 480 objects, 576 linked queries and 144 absent queries. |
| 04:00–05:15 | 2 | 5 | Trace Keywords, MiniLM and DeepSeek. Explain what goes into each search and how a suggestion reaches the user. |
| 05:15–06:20 | 2 | 6 → browser, tab A | Compare both models on the red bottle in example 307. |
| 06:20–07:05 | 2 | Browser, tab B | Repeat on the earbud case in example 671. Check the first-place item and its display status. |
| 07:05–08:00 | 2 | 7 | Return to the saved bottle result. Explain the two near misses. |
| 08:00–09:35 | 3 | 8 | Compare Keywords and MiniLM on the full local test. |
| 09:35–10:55 | 3 | 9 | Compare MiniLM and DeepSeek on the 16 paired queries. Give the denominator for each metric. |
| 10:55–12:10 | 3 | 10 | Explain the limits of synthetic evidence and the proposed volunteer test. |

## What to show on screen

Click **Compare MiniLM and DeepSeek** once in each prepared tab. A click runs one local search and one paid DeepSeek request. Only use fictional reports. Each column lists five ranked candidates. **Shown** marks an automatic suggestion. **Tentative** means the candidate is available for manual inspection. The elapsed time in the browser includes the request.

| Example | Clue to check | MiniLM in the saved run | DeepSeek in the saved run |
|---|---|---|---|
| 307 · red bottle | Bicycle sticker **and** three parallel marks. Target `F-7B8BA52`. | Target ranked fourth, tentative. No automatic suggestions. | Target missed the top five. One suggested flask had a floral sticker, the other a slanted scratch. |
| 671 · black earbud case | Wave-shaped sticker **and** a scuffed corner. Target `F-3AB788D`. | Target ranked first, tentative. | The same target ranked first and was shown. |

Read the live responses as they appear. If a response differs, identify the saved run explicitly when returning to the slides. If the API is unavailable, keep the local result on screen and use the recorded figures on slides 7 and 9.

## Results to quote

| Outcome on the same 16 reports | MiniLM | DeepSeek Flash |
|---|---:|---:|
| Known item ranked in the first five | 12/12 | 11/12 |
| Known item automatically shown | 5/12 | 9/12 |
| Absent report triggered a suggestion | 1/4 | 3/4 |
| Median request time, with the local index ready | 3.4 ms | 860 ms |

Each method searched the full registry. The two examples illustrate how ranking and automatic display can differ. The four absent cases give only a preliminary estimate of false alerts. The [paired run log](results/independent_pilot.json) contains the rankings, displayed records and timings.
