# results

quick numbers from a recent run on the full SMS spam collection (5,574 msgs,
80/20 stratified split, seed 42).

## Multinomial Naive Bayes (alpha=0.1, TF-IDF 1-2 grams, max_features=5000)

| metric    | value  |
|-----------|--------|
| accuracy  | 0.9785 |
| precision | 0.989  |
| recall    | 0.846  |
| f1        | 0.912  |

confusion matrix [ham/spam]:
```
[[965,   1],
 [ 23, 126]]
```

## Logistic Regression (C=1.0, same features)

| metric    | value  |
|-----------|--------|
| accuracy  | 0.9758 |
| precision | 1.000  |
| recall    | 0.819  |
| f1        | 0.901  |

NB has slightly higher recall, LR has slightly higher precision. NB is
faster to train so we keep it as the default in `configs/default.yaml`.
