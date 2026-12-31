# Experimental results — model portability

The original v1.3.1 model export contains four reference eye crops (two open, two closed), their original MATLAB HOG features and predicted labels. The supplied model has **8,110 support vectors with 1,764 features each**; these are not counts of independent training examples.

The numeric evaluation was rerun using the unchanged model export when preparing this repository.

| Check | Current result |
| --- | ---: |
| Same-image HOG maximum relative L2 error | 2.08 × 10⁻⁷ |
| MATLAB vs Python normalized pixel MAE (max) | 0.015190 (1.519%) |
| MATLAB vs Python full-pipeline HOG relative L2 error (max) | 0.079774 (7.9774%) |
| Maximum margin difference | 0.09855 |
| Original SVM prediction on exact MATLAB feature vectors | 4/4 labels agree |
| Python preprocessing + HOG + original SVM | 4/4 labels agree |
| Software regression tests | 9/9 passed |
| Overall model-parity status | EXPERIMENTAL |

The older archived report gives 2.41 × 10⁻⁷ for the same-image test; the new run on a different numerical environment produced 2.08 × 10⁻⁷. The difference is numerical and small. Full-pipeline errors remain unchanged to the shown precision.

![Archived MATLAB reference inputs and processed eye images](../images/reference-eye-outputs.png)

The displayed probabilities are the MATLAB model's score-derived posteriors for these four examples, **not accuracy**. The cases come from the original source folders and do not establish independent model generalization.

## Reproduce

```powershell
.\.venv\Scripts\python.exe diagnose_model.py
.\.venv\Scripts\python.exe scripts/record_model_results.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- [Current model-parity JSON](model-parity.json)
- [Reference cases CSV](reference-cases.csv)
- [Diagnostic output](diagnostic-run.txt)
- [Unit and HTTP API test output](test-run.txt)
- [Browser verification status](browser-smoke.txt)
- [Archived diagnostic visual](../images/archived-diagnostic.png)

No independent test accuracy, sensitivity, specificity, or on-road safety performance is claimed. The live pipeline has an experimental calibration/feature-compatibility limitation, and the webcam produces no-eye outcomes when localization fails.
