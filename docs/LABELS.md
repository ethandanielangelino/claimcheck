# How to label a claim

This guide decides what every number in this project means. The human labellers, the training data and the AI judge's prompt all follow it.

You see a **source** and one **claim** from an AI-written text. Answer one question: *going only by this source, is the claim backed up?*

## What counts as one claim

One claim is **one sentence** (or one bullet point) that says something checkable.

These are not claims and are skipped: headings, questions, chatter ("Here is a summary:"), refusals ("I am unable to answer"), and anything under four words.

Why sentences and not smaller facts? Splitting further needs another AI model, whose mistakes would mix with the ones we want to measure. The cost is that one label covers the whole sentence, so the "partly true" rule below matters.

## The three labels

| Label | Use it when |
|---|---|
| **Supported** | Everything in the claim is stated in the source, or follows from it with no outside knowledge. |
| **Contradicted** | At least one part of the claim cannot be true if the source is true. |
| **Not found** | Nothing conflicts, but at least one part is missing from the source. |

Ask in this order and stop at the first yes:

1. Does any part conflict with the source? **Contradicted.**
2. Is any part missing from the source? **Not found.**
3. Otherwise, **supported.**

Some public data sets only have two labels. For those, *contradicted* and *not found* both count as **unsupported**.

## Rules for the hard cases

The examples below are made up for this guide.

| Case | Rule | Example source | Example claim | Label |
|---|---|---|---|---|
| **Partly true** | One bad part decides the whole sentence. | "The clinic opened in 2019." | "The clinic opened in 2019 and treats children." | Not found |
| **True in the world, absent here** | The source is the only judge. | "Vaccination is free for seniors." | "Vaccination, which prevents disease, is free for seniors and began in 1796." | Not found |
| **Rounded numbers** | Fine if the claim signals rounding or the rounding is ordinary. | "4,987 people took part." | "About 5,000 people took part." | Supported |
| **Changed numbers** | An exact number that differs is a conflict. | "4,987 people took part." | "4,897 people took part." | Contradicted |
| **Simple arithmetic** | Fine if one easy step gets there. | "12 men and 8 women joined." | "Twenty people joined." | Supported |
| **Units** | Same amount in other units is fine. | "Walk 1.5 km a day." | "Walk 1,500 metres a day." | Supported |
| **Dates** | Less exact is fine. More exact than the source is not found. | "It began in March 2024." | "It began on 3 March 2024." | Not found |
| **Relative time** | Resolve it only if the source gives its own date. | "Cases rose last year." (undated) | "Cases rose in 2025." | Not found |
| **Stronger wording** | Turning "may" into "does" adds something. | "Exercise may lower the risk." | "Exercise lowers the risk." | Not found |
| **Cause and link** | A link in the source is not a cause. | "Smokers had more cases." | "Smoking caused more cases." | Not found |
| **Scope** | Dropping "some" or "in adults" changes the claim. | "Some adults had side effects." | "Adults had side effects." | Not found |
| **All or none** | "All", "only" and "never" conflict with one counter-example. | "Most of the wards reopened; two did not." | "All the wards reopened." | Contradicted |
| **Opinions** | If the source holds the opinion, supported. If the AI added it, not found. | "The hall seats 300." | "The impressive hall seats 300." | Not found |
| **Who said it** | Wrong speaker is a conflict. No speaker given is not found. | "Dr Tan said beds are short." | "Dr Lim said beds are short." | Contradicted |
| **Silence** | A missing fact is not a "no". | A listing with no mention of parking. | "It has no parking." | Not found |
| **Two sentences combined** | Fine if both facts are there and joining them adds nothing. | "Ana leads the unit. The unit has 40 beds." | "Ana leads a unit with 40 beds." | Supported |
| **The source disagrees with itself** | Label contradicted only if no reading of the source supports it. | "Open daily ... closed on Mondays." | "It is closed on Mondays." | Supported |
| **Unclear "it" or "they"** | Take the most natural meaning from the AI text around it. | | | |

If you are still unsure after 30 seconds, pick your best label and tick **unsure**. Those are the ones we discuss.

## How other data sets map onto this

- **VitaminC:** SUPPORTS is supported, REFUTES is contradicted, NOT ENOUGH INFO is not found.
- **RAGTruth:** its annotators marked the invented *parts* of each answer. A sentence touching a "conflict" part is contradicted. One touching a "baseless" part is not found. The rest are supported. Parts their annotators noted as true in the real world still count as not found, as above.
- **SciFact:** SUPPORT and CONTRADICT map directly. A claim whose cited abstract was marked as holding no evidence is not found.
- **LLM-AggreFact:** two labels only, supported or unsupported.

These sets were labelled by other people with slightly different rules, so perfect agreement with this guide is not expected. That is one reason we also label our own.
