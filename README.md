# ML Practice Notebooks

Practice work from a machine learning course, kept as a lab notebook rather than a finished project. Each notebook goes end to end: clean the data, train, tune, and read the result honestly.

## Day 1 — Hyperparameter optimization

Random Forest tuning on two tabular datasets, each tuned twice, once with Optuna and once with Hyperopt, so the two libraries could be compared on the same search space.

### Bengaluru house prices (regression)

13,320 rows down to 7,340 after cleaning: `total_sqft` ranges converted to their average, `bhk` extracted from the size column, unused columns dropped, price-per-sqft outliers removed, rare locations grouped, then one-hot encoded into 229 features.

| Tuner | Validation R² | Best parameters |
| --- | --- | --- |
| Optuna | 0.8768 | `n_estimators=216, max_depth=27, min_samples_split=10, min_samples_leaf=1` |
| Hyperopt | 0.8782 | `n_estimators=380, max_depth=27, min_samples_split=10, min_samples_leaf=1` |

### Churn modelling (classification)

10,000 rows; identifier columns dropped and the categoricals one-hot encoded.

| Tuner | Validation accuracy | Best parameters |
| --- | --- | --- |
| Optuna | 0.8644 | `n_estimators=136, max_depth=22, min_samples_split=4, min_samples_leaf=4` |
| Hyperopt | 0.8644 | `n_estimators=335, max_depth=15, min_samples_split=5, min_samples_leaf=4` |

The accuracy hides the interesting part. On the held-out set the model finds non-churners well (f1 0.92) and churners badly (f1 0.59, recall 0.46), which is the class the business actually cares about. Accuracy alone would have made this look finished.

## Day 2 — CNN image classification

- **CIFAR-10 baseline** — a small CNN over 10 epochs, 68.4% test accuracy.
- **Callbacks and Gabor filters** — accuracy climbing from 0.47 to 0.61 across the epochs, with a per-class report at the end.
- **Overfitting, augmentation and dropout** — a smaller dataset where overfitting shows up immediately, then data augmentation and dropout to fight it; validation accuracy reached 0.75.

## What I took from it

- Optuna and Hyperopt land in nearly the same place when the search space is the same, so the library matters less than the space you give it.
- On images the architecture is the easy part; callbacks, augmentation and dropout decide whether the numbers hold.
- The per-class report matters more than the single accuracy number.

## Notes

The datasets are included so the notebooks run as they are. This is learning material, not production code.
