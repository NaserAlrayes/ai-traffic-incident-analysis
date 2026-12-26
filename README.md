# Traffic Incident Analysis with Machine Learning

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)

A machine learning pipeline that works on 50,010 traffic incident records and does three things:

1. **Predicts severity** (1 Minor to 4 Critical) from what is known when an incident is reported
2. **Groups traffic conditions** into risk levels with clustering
3. **Flags unusual traffic** for an operator to check

## Results

| Model | Test macro F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| **Logistic Regression** (degree-2 terms) | **0.744** | 0.812 | 0.785 |
| Random Forest | 0.737 | 0.791 | 0.780 |
| Gradient Boosting | 0.735 | 0.795 | 0.776 |
| K-Nearest Neighbours + SMOTE | 0.720 | 0.815 | 0.761 |
| Baseline (always "Critical") | 0.178 | 0.250 | 0.552 |

The classes are very imbalanced (35 : 1), so models are compared on **macro F1**, which counts every severity level equally. Bootstrap intervals show the top three models are statistically tied. Logistic Regression was chosen for its cross-validation score and simplicity, and all of its test errors are only one severity level off.

![Model comparison](images/model_comparison.png)

![Confusion matrices](images/confusion_matrices.png)

## How it works

**Cleaning.** Handles empty rows, duplicates, text in number columns, inconsistent labels, impossible values and broken dates. Only 17 rows are removed. Missing values are imputed inside the scikit-learn pipeline, fitted on training data only.

**Leakage check.** `Risk_Score` turned out to be an exact formula containing the target (R² = 1.0), and `Emergency_Response_Time` is only known after the incident. Including them pushes macro F1 from 0.749 to 0.967 and 1.000, so both were removed.

![Leakage evidence](images/leakage_evidence.png)

**Feature selection.** Mutual information, Random Forest importance and forward selection cut 63 candidates to 6: traffic density, accident history, vehicle count, road work, holiday and adverse weather.

**Clustering.** K-Means with k = 6 (elbow method and silhouette score) gives groups that range from 10 % to 94 % critical incidents. The gap statistic finds no natural clusters, so these are practical risk levels, not separate natural groups.

![Clusters](images/clusters.png)

**Anomaly detection.** An IQR rule on vehicles per lane, and an Isolation Forest on nine traffic features.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook traffic_incident_analysis.ipynb
```

It also runs in Google Colab. The dataset is not included in this repository. The notebook expects an Excel file named `Dataset_Brief_1.xlsx` in the same folder. All outputs are saved in the notebook, so you can read the results without running it.

## Limitations

- The data is synthetic, so the findings do not transfer directly to real roads.
- All four models stop at about 0.72 to 0.75 macro F1, which suggests the features set the limit.
- Severity is treated as unordered labels. An ordinal model could do better.
