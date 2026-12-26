# Aspect Lens -- Review Intelligence Console

A Customer Review Sentiment Analyzer built for T.I.M.E.'s Generative AI mini-project **AI-03**. Reviews are
classified Positive / Neutral / Negative, broken down by aspect (price, quality, delivery, packaging,
service), and summarised into the top complaints per product -- all through a small Streamlit console rather
than a bare upload-table-chart page.

![status](https://img.shields.io/badge/status-ready%20to%20deploy-E3883D)

## Why it looks different from a default template

- A custom dark theme (`.streamlit/config.toml`) with a deliberately **non-default teal/amber/slate**
  sentiment palette instead of the usual green=good / red=bad, applied consistently across the results
  table, charts, and pills.
- A tabbed "console" layout (Intake / Signal Breakdown / Complaint Digest / Test & Audit) instead of one
  long scrolling page.
- The aspect-wise chart is a **diverging bar chart** (positive bars right, negative bars left of zero) built
  in Altair, not a default grouped bar chart -- it reads at a glance which aspects are net-positive vs.
  net-negative.
- A **Test & Audit tab** surfaces the Responsible AI checklist and the live `test-log.md` inside the app
  itself, so a reviewer doesn't have to go spelunking through files to see the testing story.
- Reviews are classified in **validated batches with automatic, shrinking retries** (see "How the AI rule is
  enforced" below) instead of one review per API call or a single giant call with the whole CSV.

## Project layout

```
app.py                      Streamlit UI (4 tabs: Intake, Signal Breakdown, Complaint Digest, Test & Audit)
core/
  ai.py                      All Groq contact: batching, strict JSON validation, retry-not-patch, error handling
  analytics.py               Pure-pandas aggregates (ratings, per-product counts, aspect pivot, mismatches)
  pii.py                     Regex-based PII scrubber (emails, phone numbers, greeted/signed names)
prompts/
  classify_system.md         System prompt: the label/aspect vocabulary rules
  classify_user.md            Current (v2) batch-classification prompt
  complaint_system.md / complaint_user.md   Top-3-complaints prompt
  CHANGELOG.md                The one documented prompt change (v1 -> v2) and how to re-test it
  archive/classify_user_v1.md The earlier, looser prompt kept for the before/after comparison
data/
  product_reviews.csv         130-row synthetic sample dataset (see "Dataset" below)
  test_cases.json             10 curated test cases, including the 3 mandated edge cases
scripts/
  generate_dataset.py         Regenerates product_reviews.csv from a fixed seed
  run_tests.py                Runs test_cases.json against Groq and appends results to test-log.md
tests/
  test_pii_and_analytics.py   Unit tests for the scrubber and the pandas aggregates (no network, no key)
  test_ai_validation.py       Unit tests for the validator and the batch/retry loop, using a fake Groq client
test-log.md                   Testing instructions + where automated runs get logged
.env.example                  Template for GROQ_API_KEY / GROQ_MODEL -- copy to .env, never commit the real one
.streamlit/config.toml        Custom theme
requirements.txt / requirements-dev.txt
```

## Dataset

`data/product_reviews.csv` (130 rows, columns `review_id, product, rating, review_text, review_date`) is
**synthetic**, produced by `scripts/generate_dataset.py` from a fixed random seed (42). It mixes eight
fictional products, phrase templates per aspect/sentiment, and a handful of naturally-occurring sarcastic /
mixed / Hinglish-style reviews for realism. Nothing in it is a real customer or a real review. Regenerate it
any time with:

```
python scripts/generate_dataset.py
```

## AI workflow and prompts

**Model:** `llama-3.3-70b-versatile` on Groq (configurable via `GROQ_MODEL` in `.env`/secrets). Chosen for
Groq's JSON-mode support and a good quality/speed/cost balance for a 100+ row batch job.

**Classification (`prompts/classify_system.md` + `classify_user.md`):**
1. Reviews are PII-scrubbed (`core/pii.py`), then grouped into batches of 8 -- never the whole CSV in one
   prompt.
2. Each batch is sent with the exact allowed sentiment values and aspect vocabulary spelled out in the
   prompt itself, asking for strict JSON: `{"results": [{"review_id", "sentiment", "reason", "aspects": [{"aspect", "sentiment"}]}]}`.
3. `core/ai.py::_validate_item` re-checks every item against the 3-value sentiment set and 5-value aspect
   set. Anything invalid is **not corrected by hand** -- it's dropped back into a retry queue, re-sent in a
   smaller batch (shrinking on each retry), and if it still can't be resolved after the retry budget, it's
   reported as unresolved and shown in the UI as `Unparsed`.
4. Genuine API failures (auth, network, rate limit) are kept separate from "invalid JSON" and surfaced as
   their own error message in the UI, instead of being silently absorbed into the retry count.

**Complaint digest (`prompts/complaint_system.md` + `complaint_user.md`):** given only the reviews pandas has
already filtered to one product's Negative rows (scrubbed, nothing else), asks for up to 3 complaints as a
validated JSON list.

**The one documented prompt change:** see `prompts/CHANGELOG.md` for what changed between the original
looser prompt (`prompts/archive/classify_user_v1.md`) and the current one, and how to re-run both for a
before/after comparison with your own key.

## Where pandas does the work (never the LLM)

`core/analytics.py` computes every count, average and cross-tab the UI shows:
- rating distribution and reviews-per-product (shown on the Intake tab before any AI call is made)
- the aspect x sentiment pivot that feeds the diverging chart
- the rating-vs-AI-sentiment mismatch table (flagging disagreements for a human to look at -- never used to
  overwrite the AI's label)

The LLM is only ever asked for a label, a one-line reason, an aspect list, or a 3-item complaint summary --
never a count.

## Running it locally

```bash
git clone <your-repo-url>
cd review-analyzer
python -m venv .venv && source .venv/bin/activate   # or your preferred env tool
pip install -r requirements.txt
cp .env.example .env    # then edit .env and add your real GROQ_API_KEY
streamlit run app.py
```

Toggle "Use the bundled sample dataset" on the Intake tab, or upload your own CSV with the required columns.

## Testing

### Automated unit tests (no network, no API key)

```bash
pip install -r requirements-dev.txt
pytest
```

These cover the PII scrubber, the pandas aggregates, the strict validator, and the full batch/retry loop
(against a fake Groq client, so they run anywhere). They were run and passing at the time this repo was
prepared.

### Live test log (needs your own Groq key)

`test-log.md` ships close to empty on purpose -- it documents *how* to run it, because this repo doesn't
ship a key:

```bash
python scripts/run_tests.py --prompt-version v2
python scripts/run_tests.py --prompt-version v1   # for the before/after comparison
```

Both append a dated, auto-generated results table to `test-log.md`. The 10 cases in `data/test_cases.json`
include the 3 mandated edge types: `T4` sarcastic, `T5` mixed, `T6` Hinglish (see `test-log.md` for what to
check by hand on those three, since a genuinely mixed or code-switched review doesn't have one
uncontroversial "correct" label).

## Responsible AI checks

- **PII:** `core/pii.py` strips emails, phone numbers, and names following a greeting/sign-off before any
  text reaches the Groq API. This is also surfaced live in the app's Test & Audit tab.
- **No real personal data:** the bundled dataset is synthetic and seeded (see "Dataset" above).
- **Rating vs. sentiment mismatches:** reported, not auto-corrected -- a human decides what a disagreement
  means.
- **Strict label validity:** enforced by `core/ai.py::_validate_item`, with rejection + re-request rather
  than hand-fixing, per the assignment's critical AI rule.

## Deploying

1. Push this repo to GitHub (see below).
2. On [Streamlit Community Cloud](https://streamlit.io/cloud), create a new app pointing at `app.py` on your
   `main` branch.
3. In the app's **Settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_real_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Deploy, then confirm it runs end-to-end on the bundled sample CSV.
5. **Live app link:** `<add your Streamlit Community Cloud URL here once deployed>`

## Pushing this repo to GitHub

From inside this folder:

```bash
git init
git add .
git commit -m "Initial commit: Aspect Lens review intelligence console"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

(Create the empty repo on GitHub first, or use `gh repo create` if you have the GitHub CLI.) `.env` and
`.streamlit/secrets.toml` are already in `.gitignore` -- double-check `git status` shows nothing secret
before your first push.

## Submission checklist mapping

| Requirement | Where |
|---|---|
| `app.py`, `requirements.txt` | repo root |
| Sample CSV in `data/` | `data/product_reviews.csv` |
| `prompts/` with all prompts | `prompts/` (system + user + changelog + archived v1) |
| `.env.example`, no secrets | `.env.example` |
| Meaningful commit history | build it incrementally as you push -- see suggested commits below |
| API key in Secrets, not code | `core/ai.py::_secret()` reads only `st.secrets` / `.env`, nothing hardcoded |
| Problem & dataset source | this README, "Dataset" section |
| AI workflow and prompts | this README, "AI workflow and prompts"; full text in `prompts/` |
| Model name used | this README, "AI workflow and prompts" |
| Test results (pass/fail) | `test-log.md` (run `scripts/run_tests.py` with your key to populate) |
| Improvement and re-test | `prompts/CHANGELOG.md` |
| Responsible AI checks | this README + the in-app Test & Audit tab |
| Live app link | fill in after deploying, above |

### Suggested commit sequence (for "meaningful commit history")

```
1. scaffold project structure, requirements, .gitignore
2. add core/pii.py and core/analytics.py + unit tests
3. add core/ai.py (batching, validation, retry) + unit tests
4. add prompts/ (v1 archive, v2 current, changelog)
5. add data/ (generator script + generated CSV + test cases)
6. add app.py (Streamlit UI)
7. add test-log.md, README.md, final polish
```
