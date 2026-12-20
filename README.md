<p align="center"><img src="app/static/logo.png" width="260" alt="BKL logo"></p>

# BKL — Business, Kept Literal

**A 1.5B model, fine-tuned on a laptop, that reads one work email and tells you what it actually wants from you: the asks, owners, deadlines, meetings, shared items and people, as JSON, with nothing invented.**

Qwen2.5-1.5B-Instruct + QLoRA, trained on 1,000 human-labelled Enron emails (MailEx) plus 300 synthetic modern-jargon emails. Served on a Web Page, where `model` switches between `tuned`, `hosted` (Gemini) and `base`, with a two-screen web UI on top.

THWS *Foundations of NLP*, hands-on assignment, Brief 25 ("LoRA fine-tune of a small model"). Team: **Priyam Jha, Abin Skaria, Dhrumil Desai**.

---

## Results

All numbers are on the **locked MailEx test set** (375 real Enron work emails, human labels, SHA-256 checked before every run). Greedy decoding for every model.

| Model | Asks F1 | Owner acc. | Due EM | Meetings F1 | Shared F1 | People F1 | needs_reply acc. | Invented-ask rate ↓ | Valid JSON | s / email |
|---|---|---|---|---|---|---|---|---|---|---|
| Base 0-shot | 0.078 | 0.143 | 0.286 | 0.103 | 0.102 | 0.244 | 0.603 | 0.112 | 0.997 | 0.626 |
| Base 3-shot | 0.062 | 0.444 | 0.889 | 0.226 | 0.007 | 0.247 | 0.515 | 0.051 | 0.835 | 0.778 |
| Tuned N=1,000 (3 seeds) | **0.601 ± 0.005** | 0.628 ± 0.024 | **0.961** ± 0.006 | 0.215 ± 0.042 | 0.494 ± 0.013 | 0.173 ± 0.032 | **0.875** ± 0.006 | 0.174 ± 0.028 | 0.996 | 1.223 |
| Tuned N=1,000 + 300 jargon (seed 0, **served**) | 0.566 | **0.662** | 0.959 | 0.286 | **0.519** | 0.210 | 0.864 | 0.194 | 0.995 | 1.320 |
| Gemini 3.5 Flash Lite (hosted) | 0.551 | 0.325 | 0.854 | **0.319** | 0.366 | **0.345** | 0.752 | 0.306 | 1.000 | 0.706 |

**In one line:** the fine-tuned 1.5B model beats the untuned base model by about 8× on asks F1 and beats Gemini 3.5 Flash Lite on asks, owners, deadlines, shared items and reply detection, while inventing far fewer asks than Gemini. Gemini stays better at meetings and people (see [Findings](#findings)). The base models' low invented-ask rates are not a strength: they find almost no asks at all.

![Data-scaling curve](results/curve_test.png)

*Asks F1 and invented-ask rate against the number of training emails (0 = base model, zero-shot; error bar = std over 3 seeds; dashed = Gemini). Asks F1: 0.078 → 0.423 (N=100) → 0.509 (250) → 0.534 (500) → 0.601 (1,000).*

### Modern jargon probe

MailEx emails are from 2000–2001 and contain almost no modern buzzword jargon ("circle back", "loop in", "EOD", "take it offline"). We therefore wrote **20 modern jargon emails by hand** as a separate probe set. Their labels were written by an AI assistant and not checked by humans, so treat this table as indicative only (20 emails).

| Model | Asks F1 | Owner acc. | Due EM | Meetings F1 | Shared F1 | People F1 | needs_reply acc. | Invented-ask rate ↓ | Valid JSON |
|---|---|---|---|---|---|---|---|---|---|
| Base 0-shot | 0.286 | 0.333 | 0.333 | 0.364 | 0.348 | 0.400 | 0.700 | 0.000 | 1.000 |
| Base 3-shot | 0.250 | 0.500 | 0.000 | 0.333 | **0.857** | 0.348 | 0.550 | 0.000 | 0.700 |
| Tuned, MailEx only (seed 0) | 0.800 | 0.750 | 0.583 | 0.333 | 0.240 | 0.244 | 0.950 | 0.300 | 1.000 |
| Tuned + 300 jargon (seed 0, served) | 0.889 | 0.750 | **0.750** | 0.333 | 0.400 | 0.667 | 0.950 | 0.100 | 0.950 |
| Gemini 3.5 Flash Lite (hosted) | **0.923** | 0.750 | 0.417 | **0.909** | 0.800 | **0.960** | 0.950 | 0.100 | 1.000 |

Adding 300 synthetic jargon emails cut invented asks on the probe from 0.30 to 0.10 and lifted people F1 from 0.24 to 0.67. On the MailEx test set, compared with the MailEx-only model of the same seed, it cost 0.036 asks F1 (0.602 → 0.566, about 7× the seed spread) and invented slightly more asks (0.179 → 0.194), but improved owner (0.651 → 0.662), meetings (0.262 → 0.286), shared (0.480 → 0.519) and people (0.139 → 0.210). We serve the mixed model because the tool is meant for modern email; the MailEx-only adapter is kept in `adapter_mailex_only/`.

### Summary faithfulness

The `summary` field has no reference answer, so it is checked by a **Gemini yes/no judge** ("Is every statement in the summary supported by the email?").

- **Judge validation:** the team rated 28 dev summaries by hand. The judge agreed on **0.679** of them. Before a final second read of 2 labels, every disagreement was the judge saying "faithful" where the humans said "no", so the judge is **lenient** and its rates below are **upper bounds**.
- **Test (50 fixed emails):**

| Model | Summaries judged | Faithful (of judged) | Faithful (of all 50) |
|---|---|---|---|
| Base 3-shot | 42 | 0.643 | 0.540 |
| Tuned, MailEx only (seed 0) | 50 | 0.800 | 0.800 |
| Tuned + 300 jargon (seed 0, served) | 49 | 0.898 | 0.880 |
| Gemini 3.5 Flash Lite (hosted) | 50 | 0.940 | 0.940 |

"Of all 50" counts an email without a usable summary as not faithful.

### Cost and latency

| | Where it runs | API cost / 1,000 emails | Latency |
|---|---|---|---|
| Tuned / Base (Qwen2.5-1.5B, 4-bit) | NVIDIA RTX 5060 Laptop GPU, 8 GB | €0 | batched (8 emails per batch): tuned ≈ 1.2–1.3 s / email, base ≈ 0.6–0.8 s / email; a single request in the UI takes ≈ 3–10 s |
| Gemini 3.5 Flash Lite | Google cloud | $0 on the free tier; **$0.44** on the paid tier | ≈ 0.7–1.8 s per request (0.7 s in the test run, 1.77 s in the cost run a day later) |

Paid-tier price checked on 20 Dec 2026: $0.30 per 1M input and $2.50 per 1M output tokens; measured on 17 dev emails: 307.5 input and 139.8 output tokens per email, 0 thinking tokens (`results/cost_hosted.json`).

Training cost (same laptop):

| Run | Examples kept (≤ 1,024 tokens) | Train time |
|---|---|---|
| N=100, seed 0 | 100 | 90 s |
| N=250, seed 0 | 248 | 229 s |
| N=500, seed 0 | 498 | 457 s |
| N=1,000, seeds 0 / 1 / 2 | 998 | 916 / 933 / 943 s |
| N=1,000 + 300 jargon, seed 0 | 1,298 | 1,198 s |

The LoRA adapter is about 37 MB.

---

## What the model does

**Input:** the text of one English work email (no thread, no metadata).
**Output:** exactly one JSON object:

```json
{
  "summary": "Daniel asks you to draft the budget slides before Thursday's sync and wants to move your 1:1 from Friday to Monday 10am.",
  "needs_reply": true,
  "asks": [{"task": "take a first pass at the budget slides", "owner": "Priya", "due": "before Thursday's sync"}],
  "meetings": [{"what": "1:1", "when": "Monday 10am", "change": true}],
  "shared": [],
  "people": ["Priya", "Daniel"]
}
```

- `summary`: one or two plain-English sentences saying what the email really means.
- `asks`: requests for action or information; `owner` and `due` are copied from the email or `null`. Deadlines are never invented.
- `meetings`: meeting requests (`change: false`) and changes (`change: true`, with the new time).
- `shared`: information delivered in this email. `people`: people named as involved.
- Empty lists are valid. **Inventing asks in an email that has none is the main failure we measure** (invented-ask rate).

---

## Quick start

Requirements: Windows or Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with CUDA 12.8+ (an RTX 50-series GPU needs this) and about 8 GB VRAM. The commands below are for PowerShell.

```powershell
uv sync                                    # installs PyTorch cu128, transformers, peft, trl, bitsandbytes, ...
setx GEMINI_API_KEY "<your key>"           # only for model=hosted and the judge; open a new window afterwards
uv run uvicorn app.server:app --port 8000  # loads base model + adapter/ in 4-bit
```

Open <http://127.0.0.1:8000> and click the start screen:
- **Simplify:** paste an email (or click one of the example emails), pick Tuned / Hosted / Base, read the plain meaning and the action card.
- **Compare models:** the original email next to the answers of all three models.
- While a model is answering, a loading screen with rotating characters covers the page. Reloading the page starts fresh: the email and all answers are cleared.

### The API

```powershell
$body = @{ model = "tuned"; messages = @(@{ role = "user"; content = "Hi Priya, can you send me the Q3 numbers by Friday? Thanks, Daniel" }) } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

The response has the OpenAI chat-completion shape; `choices[0].message.content` holds the JSON answer. `model` must be `tuned`, `hosted` or `base` (anything else returns HTTP 400). Any OpenAI-compatible client works with `base_url="http://127.0.0.1:8000/v1"`; the API key is ignored.

---

## Reproduce everything

Run from the repo root. Times are for the RTX 5060 Laptop GPU.

| Step | Command | Time |
|---|---|---|
| 1. Data | Download the MailEx zip from the [MailEx README](https://github.com/salokr/Email-Event-Extraction) (Google Drive link; the Hugging Face copy's train split is incomplete), unpack to `data/raw/mailex_gdrive/`, then `uv run python -m core.data` | seconds |
| 2. Training summaries | `uv run python -m core.summaries` (Qwen2.5-7B-Instruct, 4-bit, writes `data/train_summaries.jsonl`) | ≈ 30 min |
| 3. Synthetic jargon emails | `uv run python -m core.jargon` (writes `data/jargon_train.jsonl`, seed 0) | seconds |
| 4. Training | `uv run python -m core.train --n 1000 --seed 0` (also `--n 100/250/500`, `--seed 1/2`); mixed model: `--n 1000 --seed 0 --jargon 300` | 1.5–20 min per run |
| 5. Evaluation | `uv run python -m core.evaluate --split test --system tuned --adapter checkpoints\n1000_seed0` (`--system base0 / base3 / hosted`; `--split dev / test / jargon_dev / jargon_test`) | ≈ 8 min per local run on test |
| 6. Gemini cost | `uv run python -m core.cost` | ≈ 2 min |
| 7. Summary judge | `uv run python -m core.judge validate`, then `uv run python -m core.judge test` (`core.judge sheet` writes a new, empty rating sheet for 10 dev emails × base 3-shot / tuned / Gemini and **overwrites the rated one**) | 5–20 min |
| 8. Tables and curve | `uv run python -m core.report` (writes `results/results_tables.md`, `results/curve_test.png`) | seconds |

`data/train.jsonl`, `dev.jsonl`, `test.jsonl`, `train_summaries.jsonl`, `jargon_*.jsonl` are already in the repo, so steps 1–3 are only needed to rebuild them. Gemini's free tier returns frequent `503 high demand` errors; evaluation and judge results are cached per email, so a run can simply be restarted: `do { uv run python -m core.judge test } while ($LASTEXITCODE -ne 0)`.

---

## Method

**Data: MailEx** (Srivastava et al., EMNLP 2023): Enron threads with event and argument annotations made by two native English annotators (Cohen's κ 0.79 / 0.81). `core/data.py` maps the event types to our fields with simple substring rules on the argument names (`Request_*` → asks / meetings, `Deliver_*` → shared, `Amend_Meeting_Data` → meeting change with the *revised* time, Member/Owner arguments → people, pronouns dropped). Official split by thread: **train 2,754 / dev 389 / test 375** emails after removing empty placeholder emails and 91 training emails whose normalized text also appears in dev or test. No thread appears in two splits. Train is shuffled once (seed 0), so the first 100 / 250 / 500 / 1,000 lines are nested subsets.

**Summaries for training:** MailEx has no summaries. Qwen2.5-7B-Instruct (4-bit, local) wrote one for each of the 1,000 training emails, given the email and its gold fields. All other fields are human labels. Dev and test need no reference summaries.

**Synthetic jargon data:** `core/jargon.py` builds 300 emails from templates (10 jargon ask patterns such as "take a first pass at", "loop in", "double-click on", openers like "circling back", fillers like "happy to take it offline", meeting moves, shared documents). Email and label are assembled from the same pieces, so the labels are correct by construction; filler never produces an ask, and meeting changes carry the new time. Not quality-checked beyond that.

**Training:** QLoRA SFT with TRL `SFTTrainer` and PEFT. Base model in 4-bit NF4 (bf16 compute), LoRA r = 16, α = 32, dropout 0.05 on all linear layers, learning rate 2e-4, 3 epochs, batch 2 × gradient accumulation 8, max length 1,024 tokens, gradient checkpointing. Prompt–completion format with completion-only loss and Qwen's own chat template; the same system prompt (`core/prompt.py`) is used in training, evaluation and serving.

**Evaluation (`core/evaluate.py`):**
- Strings are lowercased, stripped of punctuation and whitespace-collapsed.
- An ask matches a gold ask if their `task` strings have token-overlap F1 ≥ 0.5 (greedy one-to-one matching); the same rule is used for meetings (`what`) and shared items. People use exact set matching.
- Owner accuracy and due exact match are computed over matched asks.
- Guard metrics: valid JSON (invalid = all fields empty), invented-ask rate (emails with no gold ask where the model outputs at least one), answer length.
- **Test discipline:** prompt wording, few-shot examples, the match threshold and all decisions were made on dev. The test set was used once for the baselines and once at the end for all final numbers. The tuned runs were evaluated on test a second time only after a bug found on dev was fixed (see [Findings](#findings)); the v1 numbers are kept. The mixed jargon run is one extra, single-seed run added at the end. Seed noise is reported as mean ± std over 3 seeds.

**Serving:** FastAPI (`app/server.py`) with one loaded 4-bit model; `base` runs the same model with the LoRA adapter disabled (`peft.disable_adapter()`), `hosted` forwards to Gemini with the same system prompt. The UI (`app/static/`) is plain HTML, CSS and JavaScript calling only the endpoint.

**Hosted model:** Gemini 3.5 Flash Lite via the free Gemini API. Gemini 3.8 Flash was not usable: on our free tier it allows only 5 requests/min and 20/day, far below the ≈ 600 evaluation calls; 3.5 Flash Lite allows 15/min and 500/day.

---

## Findings

- **Fine-tuning works with 1,000 examples.** Asks F1 rises steadily with data (0.078 → 0.601). The base model, even with 3 examples in the prompt, misses most plain requests ("Please restore…", "Let me know"), invents details (times, owners, "due: immediately") and breaks the JSON format in 16 % of 3-shot answers.
- **The tuned model beats Gemini on the structured fields it was trained on** (asks, owner, due, shared, needs_reply, invented asks). Gemini often writes `owner: "you"` and lists real requests that MailEx's annotators missed, which counts against it.
- **Empty-list collapse for `people`.** The MailEx-only model (seed 0) outputs a non-empty `people` list for only 29 of 389 dev emails (7 %), although 39 % of its training targets have one. With greedy decoding, the token `]` right after `"people": [` carries about 61 % of the training probability, while non-empty lists spread their probability over many different first tokens, so the single most likely continuation is the empty list. `meetings` is under-predicted in the same way, less strongly (6 % of dev answers vs 8 % of training targets). The synthetic jargon data, where every email names its people, softens this (people F1 0.139 → 0.210 on MailEx for seed 0, 0.24 → 0.67 on the probe). A proper fix (sampling, constrained decoding, per-field prompts) is future work.
- **A prompt bug we found and fixed (v1 → v2).** The first summary-writer prompt contained the example "Tom asks you to send the report by Friday". 73 of 1,000 training summaries picked up an invented "Tom", and the tuned model learned to invent senders and Friday deadlines (24 / 11 of 389 dev summaries). We replaced the example with an explicit rule, regenerated the summaries (0 leaks), retrained all runs and re-evaluated. Asks F1 on test went from 0.561 ± 0.017 (v1) to **0.601 ± 0.005** (v2). The v1 results are kept in `archive_v1/`.
- **Label noise caps every score.** MailEx labels are human but sometimes clause-like (`shared: "was"`, a verb as a person, missed requests), and labels were made with the thread visible while our model sees one email. Inspection of 30 test records found no systematic conversion bug.
- **Synthetic data trades a little in-domain accuracy for robustness.** One mixed run cost 0.036 asks F1 on MailEx but made the model invent fewer asks on modern jargon and write more faithful summaries (judge 0.88 vs 0.80 of 50).

## Limitations

- The probe set is small (20 test + 8 dev emails), and its labels are AI-written; the same assistant wrote the synthetic generator, although the probe uses different phrasing on purpose.
- The mixed model was trained with one seed only, so its own seed spread is unknown.
- Few explicit deadlines in MailEx: only 18 test asks have a gold deadline, so due exact match rests on few cases.
- The faithfulness judge is lenient (agreement 0.679 with 28 human ratings), so faithfulness rates are upper bounds.
- English only; one email at a time, no thread context.
- Single-request latency of the local model (several seconds on long emails) is higher than Gemini's.
- Not covered: preference training (DPO) for the post-training topic; it is the natural next step to punish invented asks directly.


## Repository layout

```
core/            NLP code (never imports app/)
  config.py      paths, model names, hyperparameters, test-set hash
  data.py        MailEx -> data/{train,dev,test}.jsonl, overlap check
  prompt.py      system prompt, message building, target serialization
  summaries.py   Qwen2.5-7B writes the training summaries
  jargon.py      synthetic modern-jargon training emails
  train.py       QLoRA SFT for one N / seed / jargon setting
  infer.py       model loading, local and hosted generation, simplify()
  evaluate.py    predictions (cached) and metrics
  cost.py        Gemini token counts, latency and price
  judge.py       summary-faithfulness judge (rating sheet, validation, test)
  report.py      results tables and curve
app/             FastAPI endpoint + UI (only calls core.infer)
  server.py      /v1/chat/completions (model=tuned|hosted|base) and the static files
  static/        index.html (Simplify), compare.html (Compare models), app.js, style.css, logo files
adapter/         served LoRA adapter (1,000 MailEx + 300 jargon, seed 0)
adapter_mailex_only/  MailEx-only adapter (seed 0)
data/            train/dev/test JSONL, training summaries, jargon train/probe sets
results/         predictions, metrics, tables, curve, judge files
archive_v1/      v1 results before the prompt-leak fix
```

## Licence and attribution

- **Code:** MIT (see `LICENSE`).
- **Data:** `data/*.jsonl` are derived from **MailEx** (Srivastava et al., *MailEx: Email Event and Argument Extraction*, EMNLP 2023, [arXiv:2305.13469](https://arxiv.org/abs/2305.13469); [code](https://github.com/salokr/Email-Event-Extraction)) and are released under **CC BY-SA 4.0**, like the original. The emails come from the public Enron corpus.
- Logo made with Google Gemini image generation.
- The loading-screen character images in `app/static/characters/` are fan art of characters from *The Office* (NBC), included for a non-commercial class demo; the TV characters belong to their rights holders.
- Models: Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct (Apache 2.0); Gemini 3.5 Flash Lite via the Gemini API. Only MailEx emails and made-up demo emails were sent to Gemini.
