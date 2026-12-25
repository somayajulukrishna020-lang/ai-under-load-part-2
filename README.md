# AI Under Load, Part 2: The Hidden Cost of Cheaper AI

When a support bot reads a short text description instead of the customer's photo, does the money saved on the
model cover the cost of extra wrong refund decisions?

## What the test found

480 chats and 1,290 real calls to Gemini 3.6 Flash, on 40 real product photos, 25 December 2026.

| System, six messages | Right decisions | Cost per chat |
| --- | --- | --- |
| A, photo on every message | 40 of 40 | ₹1.46 |
| B, short text | 40 of 40 | ₹1.42 |
| B, long text | 40 of 40 | ₹2.00 |
| C1, short text, second look when in doubt | 40 of 40 | ₹1.47 |
| C1, long text | 40 of 40 | ₹2.06 |
| C2, short text, second look before a refusal | 40 of 40 | ₹1.63 |
| C2, long text | 40 of 40 | ₹2.22 |
| D, fixed record of facts | 40 of 40 | ₹1.51 |

- Short text saved ₹0.05 a chat, about 3%. One wrong refusal, assumed to cost ₹550, wipes out about 12,000 chats of
  saving.
- Photos were 10% of the bill. The model's own thinking was 70%.
- Forty clear photos can't prove that text is safe. The claims, orders and delivery dates were added for the study.

Costs are Google's list price before tax, at ₹85 to the dollar.

## Check the numbers

This needs only Python. It works out the main numbers again from the saved calls.

```
python results/check_numbers.py
```

## Set it up (Windows)

```
git clone https://github.com/somayajulukrishna020-lang/ai-under-load-part-2.git
cd ai-under-load-part-2
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

You should see `210 passed`. The tests never call a real model.

## Try it with the pretend model

```
python -m refund_lab mock-run --run try1
python -m refund_lab report --run try1
```

This is free and offline. The pretend model rolls dice, so its decisions and costs mean nothing. The report is saved in
`runs/reports/`.

## Run the real test

1. Download [ExpDate](https://felizang.github.io/expdate/index_dataset.html), then build the 40 photos:
   `python -m refund_lab make-open-data --source PATH/Products-Real/evaluation`
2. Read [docs/SCORING-RULES.md](docs/SCORING-RULES.md), then lock it: `python -m refund_lab freeze-rules`
3. See what still blocks paid calls: `python -m refund_lab live-check`
4. Run it: `python -m refund_lab live-run --run NAME`. The same name continues a stopped run.
5. Score it: `python -m refund_lab report --run NAME --kind live`

The real run cost ₹316.78 before tax and took 77 minutes.

## The five systems

| System | What it reads |
| --- | --- |
| A | The original photo, sent again on every turn |
| B | A written summary, short (about 60 tokens) or long (about 420) |
| C1 | B, plus one second look at the photo when the summary leaves doubt |
| C2 | C1, plus a second look before any refusal |
| D | A fixed record of facts in place of the summary |

C1 reopens the photo when the deciding fact is missing or unclear, when the summary contradicts itself, or
when it is about to ask the customer for more evidence. The rule is `look_reason` in `systems.py`.

## The locks on paid calls

`live-check` lists them. All five start closed:

1. `paid_calls_allowed` is true in `configs/experiment.yaml`.
2. The limit is above 0 in the same file: `trial_limit_inr` for a trial, `limit_inr` for the real pilot.
3. The scoring rules are frozen and unchanged.
4. All the photos are prepared.
5. There is an API key in a file called `.env`, as `REFUND_LAB_GEMINI_KEY=your-key`. Git ignores this file. Never
   paste the key in a chat or commit it.

Even then, both commands ask a person to type the amount before they send anything.

`live-trial` comes first. It runs every chat for one photo (`--photos 2` for two) and prints tokens and cost only.
Its answers stay in `runs/trial.db`. The report can't read that file and the pilot never reuses it, so the trial
can't become a result. Don't open the file to look at decisions.

The limit counts Google's list price before tax, and assumes the most each call should cost before sending it. As a
second safety net, set a spend cap in Google AI Studio too. Google says its cap can lag by about 10 minutes.

## Two different costs

- **Actual spend:** what was charged. A shared call counts once. The spending limit uses this one.
- **Standalone cost:** what a system would cost if it ran alone. B, C1 and C2 share a summary and a first
  decision, and each of them is counted as paying for it in full. Comparisons between systems use this one.

## Photos and licence

The photos come from ExpDate by A. C. Seker and S. C. Ahn, licensed CC BY 4.0. They aren't copied here. We renamed and
re-saved them, and blurred the date in 6. Details and limits are in [docs/DATA-SOURCE.md](docs/DATA-SOURCE.md).

## What each file does

| File | Purpose |
| --- | --- |
| `configs/experiment.yaml` | Every limit, cost and assumption, in one place |
| `configs/policies.yaml` | The refund rules, in the same words for people and AI |
| `src/refund_lab/schemas.py` | The shape of each record. Refuses private columns in a public case |
| `src/refund_lab/config.py` | Reads the settings and stops on impossible numbers |
| `src/refund_lab/files.py` | Reads and writes CSV files, and explains mistakes by row |
| `src/refund_lab/dataset.py` | Numbers the photos and checks the dataset |
| `src/refund_lab/annotation.py` | Blind forms, agreement, Cohen's kappa and tie-breaking |
| `configs/open_photos.yaml` | How the 40 photos were chosen |
| `src/refund_lab/open_photos.py` | Chooses them, hides 6 dates and works out the right answers |
| `docs/DATA-SOURCE.md` | Where the photos come from, the licence and the limits |
| `configs/google_form.js` | The script that makes the Google Form |
| `src/refund_lab/google_form.py` | Fills in that script, counts the votes and measures agreement |
| `configs/prompts.yaml` | Every word the models read |
| `configs/chat_script.yaml` | The customer's follow-up messages |
| `configs/prices.yaml` | Model prices, with the date each one starts |
| `src/refund_lab/model.py` | The shape of a request, a response and a token count |
| `src/refund_lab/mock_model.py` | The pretend model |
| `src/refund_lab/gemini.py` | The only file that can reach Gemini |
| `src/refund_lab/live.py` | The locks on paid calls |
| `src/refund_lab/photos.py` | Prepares one clean copy of each photo |
| `src/refund_lab/answers.py` | Refuses answers that are empty, malformed or impossible |
| `src/refund_lab/costs.py` | Turns tokens into rupees |
| `src/refund_lab/store.py` | The database of every attempt, and the spending limit |
| `src/refund_lab/caller.py` | Sends one call, with reuse, retries and the spending stop |
| `src/refund_lab/systems.py` | Systems A, B, C1, C2 and D, and the two kinds of chat |
| `src/refund_lab/runner.py` | Plans, shuffles, resumes and exports a run |
| `docs/SCORING-RULES.md` | How a decision is scored, in plain words |
| `docs/RISK-MATRIX.md` | What could go wrong, who should own it, and what this test doesn't cover |
| `configs/scoring.yaml` | Which test decides, and the other scoring choices |
| `src/refund_lab/scoring.py` | Labels each decision and puts a cost on mistakes |
| `src/refund_lab/stats.py` | Ranges, exact bounds, McNemar's test and pass or fail |
| `src/refund_lab/review.py` | The two forms filled in by people |
| `src/refund_lab/report.py` | Turns scores into the report |
| `src/refund_lab/freeze.py` | Records when the scoring rules were locked |
| `src/refund_lab/__main__.py` | The commands |
| `results/` | Every call and decision of the real run, and a script that checks the main numbers |
| `tests/` | Offline checks. Their labels are invented and are not results |
