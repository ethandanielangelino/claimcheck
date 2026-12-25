# ClaimCheck

**Does the AI's answer match its source?** Paste a document and an AI-written text about it. ClaimCheck marks each claim as *supported*, *contradicted* or *not found*, and shows the sentence that decides it.

The question behind it: can a small model I train myself do most of this work, so that a large paid model is only needed for the hard cases?

> **Status, 25 December 2026:** the tests, simple baselines, training code, API and site are built. **My model is not trained yet**, so there is no headline result. [docs/STATUS.md](docs/STATUS.md) lists what has and has not been run.

## Results so far

These are the simple methods my model has to beat. The full table is in [results/TABLE.md](results/TABLE.md).

| Test set | Always say "supported" | Word overlap (95% range) |
|---|---|---|
| Real AI answers (RAGTruth) | 50.0% | 67.6% (65.1% to 70.1%) |
| Science claims (SciFact) | 50.0% | 67.5% (65.1% to 69.9%) |
| Wikipedia facts (VitaminC) | 50.0% | 60.7% (58.8% to 62.6%) |

The score is balanced accuracy, which counts good and bad claims equally. Guessing gets 50%.

## How it works

```mermaid
flowchart LR
  A[AI text] --> B[Split into claims]
  S[Source] --> C
  B --> C[Small model on a CPU]
  C -->|sure| D[Label and evidence]
  C -->|unsure| E[Large model, only if you agree]
  E --> D
```

- **Same test for every method.** One script runs them all. Every number on the site comes from `results/*.json`.
- **Honest ranges.** The 95% ranges re-draw whole documents, because claims from one document tend to fail together.
- **Leak checks.** A test document is removed if 30% or more of it repeats training text. That removed 9 of the 450 documents in RAGTruth's official test split, which shared 30% to 65%.

## Limits

- One sentence counts as one claim, so a long sentence with one wrong word is marked as a whole.
- English only. The checker compares a text with its source. It does not know whether the source is true.
- The sources used for training are mostly short. Long documents are read in overlapping windows.

## Run it

You need [uv](https://docs.astral.sh/uv/) and, for the site, Node 22 or newer.

```sh
uv sync --all-extras
uv run python -m claimcheck.evaluate --score     # rebuild the tables from saved answers, seconds
uv run python -m claimcheck.data                 # download the data and run the leak checks
uv run python -m claimcheck.evaluate --method word_overlap --score
uv run pytest
```

Site and API together:

```sh
uv run uvicorn api.main:app --port 8000
cd web && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

Until the trained model is installed, the API uses word overlap and says so in every answer. To train, [open the notebook in Colab](https://colab.research.google.com/github/ethandanielangelino/claimcheck/blob/main/notebooks/train_and_evaluate.ipynb) and pick the free T4 GPU.

## What it costs

Nothing, by default. The data, training notebook, tests and simple baselines all use free tools. Gemini is switched off until you set `CLAIMCHECK_GEMINI_TIER`, both spending caps start at $0, and the public site does not offer the large model.

## Data and licences

My code is [MIT](LICENSE). The data keeps its own licences:

| Data | Used for | Licence |
|---|---|---|
| [VitaminC](https://huggingface.co/datasets/tals/vitaminc) | Training, testing | CC BY-SA 3.0 |
| [RAGTruth](https://huggingface.co/datasets/wandb/RAGTruth-processed) | Training, testing | MIT |
| [SciFact](https://github.com/allenai/scifact) | Testing only | CC BY-NC 2.0 |
| [LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) | Testing only, never training | CC BY-ND 4.0, gated |
| 50 excerpts in `sg_health/` | My own test set | CC BY, credited line by line |

Saved answers hold ids and scores only, never data set text.
