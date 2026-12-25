# Status

Last updated 25 December 2026. "Passed" means the check was run and the result was seen.

| Phase | Gate | State |
|---|---|---|
| 1. Measuring stick | Two simple methods run on **all** test sets | **Partly passed.** Done on VitaminC, RAGTruth and SciFact. LLM-AggreFact needs a Hugging Face token. |
| 2. SG Health 200 | 200 labels, agreement of 0.6 or more | **Waiting.** 50 documents, the labelling page and the agreement script are ready. Summaries need a Gemini key, then people must label. |
| 3. Strong baselines | Table with accuracy, ranges, cost and speed | **Waiting.** Code is written. MiniCheck runs in the notebook. Gemini needs a free key. Neither has been run. |
| 4. Train mine | Model card with results and seeds | **Waiting.** The full path was tested on a tiny random model. No real training has been run. |
| 5. Failure hunt | Before and after table | **Not started.** It needs the trained model's mistakes. |
| 6. Cost dial and serving | Deployed app checks a one-page document | **Partly built.** API, limits, export and cascade are tested locally. The dial shows simulated data and says so. Nothing is deployed. |
| 7. Site and report | Every number loads from `results/*.json` | **Site passed locally.** The report has no results and its page says so. |
| Final | README, case study, résumé lines, demo | **README and LEARN drafted.** The rest needs real results. |

## What Ethan needs to do, in order

1. **Accept the LLM-AggreFact terms** on its [Hugging Face page](https://huggingface.co/datasets/lytang/LLM-AggreFact) and make a read token.
2. **Run the notebook.** [Open it in Colab](https://colab.research.google.com/github/ethandanielangelino/claimcheck/blob/main/notebooks/train_and_evaluate.ipynb), pick the free T4 GPU, add the token as a secret called `HF_TOKEN`, and run the cells in order. The smoke test in section 5 prints how long the full run will take.
3. **Unzip `claimcheck-results.zip`** in the repo root.
4. **Make a free Gemini key** in a Google AI Studio project with **no billing account linked**. Put it in `.env.local` with `CLAIMCHECK_GEMINI_TIER=free`.
5. **Label the claims**, about two evenings, and ask a friend for 60.

## Staying free

Decided on 25 December 2026: this project spends nothing for now.

- **Gemini** is off until a tier is set. Google cannot charge a project with no billing account. The code cannot check this, so the key's owner must. Free daily limits differ by account and are shown in [AI Studio](https://aistudio.google.com/rate-limit). When a run hits one it saves its answers and stops. Run the same command later to carry on.
- **Free-tier text may be used to improve Google's products.** That is fine for the public data here, but not for what visitors paste, so the site does not offer the large model.
- **The cost dial uses list prices**, because it answers what each setting *would* cost. That is not money spent.
- **Training** uses a free Colab or Kaggle GPU. **Checks** run on GitHub Actions, which is free for public repos.

## What the Gemini runs would cost if paid

Prices from the [Gemini price page](https://ai.google.dev/gemini-api/docs/pricing) on 25 December 2026. Token counts are estimated, slightly high.

| Run | Calls | Gemini 3.8 Flash | Gemini 3.5 Flash-Lite |
|---|---|---|---|
| Judge 300 claims from each of 5 sets | 1,499 | about $2.87 | about $1.75 |
| Write 50 summaries | 50 | about $0.25 | about $0.16 |

**The 3.8 Flash price doubles on 1 January 2027.** LLM-AggreFact and SG Health 200 would add roughly 800 more calls.

## Changes from the build prompt

- **SciFact** is loaded from its original release, because Datasets 5 cannot run the Hugging Face version. Its official test labels were never published, so its labelled train and dev claims are the test set. Nothing is trained on them.
- **SG Health 200** is half random claims and half claims with low word overlap. A fully random 200 might hold only a few mistakes. The random half can be scored alone.
- **Temperature** cannot be fixed on current Gemini models, which ignore it. Saved answers are the only exact way to reproduce those runs.
- **Extra tools:** `onnxscript` (PyTorch's exporter needs it), `next-themes`, two open fonts, and mypy.

## Known gaps

- The notebook has not been run on Colab or Kaggle. Its commands were tested on this Mac with a tiny model.
- The Gemini calls were tested with a fake reply, never against the real service.
- The Dockerfile has not been built, because Docker is not installed here.
- A free Hugging Face Space loses its disk when it restarts, which would reset the daily spending cap. Also set a limit in Google AI Studio.
- Trained weights may fall under VitaminC's share-alike licence. Decide this before publishing them.
