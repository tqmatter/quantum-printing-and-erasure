# Reference results

These results are read from the bundled saved artifacts. They are not results of a new training or simulation run during release preparation.

## CNN classifier

The matching data and model are `dataset_real.mat` and `reference/surrogate_classifier.mat`.

| Quantity | Saved result |
| --- | --- |
| Selected training epoch | 26 |
| Held-out test samples | 7,851 |
| True positives | 2,768 |
| Missed successes | 393 |
| True negatives | 4,265 |
| False positives | 425 |
| Overall accuracy | 89.58% |
| Success recognition | 87.57% |
| Failure recognition | 90.94% |
| Predicted-success precision | 86.69% |

The classification threshold is 0.5. The selected model's training accuracy is 94.47% and validation accuracy is 89.35%.

These rates characterize the curated held-out distribution. They do not guarantee the same precision for CNN-selected optimization proposals.

## Gaussian comparison

The saved record is `reference/gaussian_search.mat`.

| Quantity | Saved result |
| --- | --- |
| Dataset minimum verified energy | 745.4714071379826 (GV/m)^2 ps |
| Gaussian minimum sampled successful energy | 1280.024997704251 (GV/m)^2 ps |
| Energy reduction relative to Gaussian | Approximately 41.76% |
| Gaussian simulations in the record | 65 |

This record was produced by the amplitude scan beginning at 0.02, followed by three refinement rounds.

To display the comparison without new LLG simulations, run `plot_gaussian_comparison`. The saved controls are reconstructed using the shared pulse generator.
