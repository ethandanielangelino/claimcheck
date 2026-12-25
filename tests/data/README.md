Two tiny samples for tests and CI. They come from **validation** splits, so no reported result depends on them.

- `fixture_vitaminc.jsonl`: 60 rows from [VitaminC](https://huggingface.co/datasets/tals/vitaminc) (Schuster et al., 2021), CC BY-SA 3.0. Text from Wikipedia. Fields renamed. These rows stay under CC BY-SA 3.0.
- `fixture_ragtruth.jsonl`: 60 rows from [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Niu et al., 2024) through `wandb/RAGTruth-processed`, MIT. Answers cut into sentences.
