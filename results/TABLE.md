# Results

Made by `python -m claimcheck.evaluate --score`. Do not edit by hand.

Balanced accuracy, with a 95% range from re-drawing whole documents. 50% is a coin flip.
For local methods the cost is measured time multiplied by the machine price in
`config/pricing.json`.

| Data | Method | Claims (documents) | Balanced accuracy | Three-label | Unsupported caught | $ per 1,000 | Typical / slowest 5% |
|---|---|---|---|---|---|---|---|
| ragtruth_test | Always say supported | 3,000 (438) | 50.0% (50.0% to 50.0%) | n/a | 0.0% | 0.00000 | 0.0 / 0.0 ms |
| ragtruth_test | Word overlap | 3,000 (438) | 67.6% (65.1% to 70.1%) | n/a | 83.8% | 0.00002 | 0.5 / 4.8 ms |
| scifact | Always say supported | 1,258 (667) | 50.0% (50.0% to 50.0%) | n/a | 0.0% | 0.00000 | 0.0 / 0.0 ms |
| scifact | Word overlap | 1,258 (667) | 67.5% (65.1% to 69.9%) | n/a | 79.2% | 0.00001 | 0.3 / 1.4 ms |
| vitaminc_test | Always say supported | 3,000 (1,308) | 50.0% (50.0% to 50.0%) | n/a | 0.0% | 0.00000 | 0.0 / 0.0 ms |
| vitaminc_test | Word overlap | 3,000 (1,308) | 60.7% (58.8% to 62.6%) | n/a | 60.7% | 0.00000 | 0.0 / 0.0 ms |
