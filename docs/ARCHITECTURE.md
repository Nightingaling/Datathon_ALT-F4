# Smart Campus Energy Prediction — Architecture

**NTU DATATHON 2026 · Team ALT-F4**

## Scope and evidence

The repository has two distinct notebook roles:

- [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb) is the training and evaluation notebook. Its initial input cell (`ede18b3a`) reads `Track 1 Training Dataset.csv` and `Track 1 Testing Dataset.csv` from the notebook's working directory (and offers a Colab upload fallback). The README says the raw competition CSVs are not committed and that this notebook produces `model.pkl` and `predictions.csv`.
- [`prediction_notebook.ipynb`](../prediction_notebook.ipynb) is the inference notebook. Its opening markdown cell (`c6897271`) explicitly says it loads a model trained elsewhere and does no training. Its input cell (`637a4998`) reads `DATATHON_INPUT_PATH` or `test.csv`, loads `model.pkl` from the current directory, and its final cell (`68de1b48`) writes `DATATHON_OUTPUT_PATH` or `predictions.csv`.

The inference notebook source was supplied in the task and is cited below by its cell IDs and toolkit section labels. The training notebook is present in the repository, but its full source was not available for detailed inspection during preparation. Therefore, implementation details and section references for training, final artifact writing, cross-validation, and stress tests below are attributed to the README where noted, rather than represented as independently verified notebook code. No `model.pkl` upload is required to understand this architecture: the model is a persisted training output, consumed as an input to inference.

## Architecture style

This is an **offline, notebook-based batch-sequential architecture**, a **pipe-and-filter variant**. In the training/prediction data path, tabular rows pass through five conceptual stages: cleaning, regime detection, adaptive gap imputation, pooled Ridge prediction, and calibration. A separate model-building activity persists a fitted bundle; the inference notebook loads that bundle and applies the same feature engineering and prediction logic to a supplied test-feature file.

It is not pure pipe-and-filter for two reasons:

1. **Shared control signal:** the regime stage derives a score and mixing weight `f`. That signal controls both train-only versus test-adapted imputation in Stage 3 and the strength of gap-row correction in Stage 5. In inference, `predict_energy` computes `f` automatically unless one is passed (`prediction_notebook.ipynb`, cells `948bddca` and `afa18a76`).
2. **Persisted artifact boundary:** the fitted model bundle is serialized as `model.pkl` by the training workflow (README, “Reproduction”; the exact training save cell was not verified here) and loaded by the separate inference notebook (`prediction_notebook.ipynb`, cell `637a4998`). Predictions are also written as `predictions.csv` by default (prediction notebook cell `68de1b48`).

There is no UI or prediction server in the described workflow: it is run as local/offline notebook batches. The inference notebook input and output contracts are documented in its opening markdown cell (`c6897271`).

## Architecture diagram

```mermaid
flowchart LR
    train[(Raw training CSV<br/>Track 1 Training Dataset.csv)]
    test[(Raw test features CSV<br/>Track 1 Testing Dataset.csv)]

    clean["Stage 1: Data Cleaning<br/>sanitize impossible or invalid values"]
    regime["Stage 2: Regime Detection<br/>schedule-model residual statistic"]
    f(("Mixing weight f"))
    impute["Stage 3: Adaptive Gap Imputation<br/>test-adapted LightGBM x2 + MLP<br/>blended with train-only LightGBM"]
    ridge["Stage 4: Pooled Ridge Regression<br/>per building type + building intercepts<br/>smooth daily / seasonal harmonics"]
    calibrate["Stage 5: Calibration<br/>gap-row correction scaled by 1 + s_extra × f"]

    model[(model.pkl<br/>serialized fitted bundle)]
    input[(Inference input<br/>DATATHON_INPUT_PATH or test.csv)]
    output[(predictions.csv<br/>one prediction column)]

    cv["Evaluation branch<br/>5-fold CV on complete rows"]
    stress["Stress tests<br/>missingness and unseen/extreme inputs"]

    train -->|"labeled training rows"| clean
    test -->|"unlabeled test features"| clean
    clean -->|"cleaned rows"| regime
    clean -->|"cleaned feature tables"| impute
    regime -.->|"regime-derived control f"| f
    f -.->|"blend weight"| impute
    impute -->|"imputed features"| ridge
    ridge -->|"linear and imputed predictions; gap mask"| calibrate
    f -.->|"gap-row correction strength"| calibrate
    ridge -->|"fitted models and preprocessing bundle"| model

    input -->|"test features, row order preserved"| clean
    model -->|"loaded fitted bundle"| ridge
    calibrate -->|"calibrated predictions"| output

    train -->|"complete labeled rows"| cv
    cv -->|"validation results / scenarios"| stress

    classDef data fill:#e8f1fb,stroke:#336699,stroke-width:1px;
    classDef stage fill:#eaf5e9,stroke:#438443,stroke-width:1px;
    classDef control fill:#fff4d6,stroke:#ad7b00,stroke-width:1px;
    classDef evaluation fill:#f3eafa,stroke:#76519a,stroke-width:1px;

    class train,test,input,model,output data;
    class clean,regime,impute,ridge,calibrate stage;
    class f control;
    class cv,stress evaluation;
```

**Legend:** Solid arrows represent row data, predictions, or model artifacts; dashed arrows represent the shared control signal `f`. Cylinders are datasets or persisted artifacts. Rounded rectangles are processing or evaluation components; the `f` circle is a control value. The CV/stress-test branch is evaluation-only and is not on the production prediction path.

> **Diagram boundary:** The training data filenames are taken from the training notebook's initial input cell (`ede18b3a`). Training-stage methods and evaluation details are described in the README's “Five-Stage Pipeline,” “Complete-Row 5-Fold Cross-Validation,” and “Stress Tests & Limitations” sections; their exact training-notebook cell IDs were not verified. The inference-side implementation and IO are grounded in the cited `prediction_notebook.ipynb` cells. The diagram is a component-level view; it does not imply a separate service or UI.

## Components

| Component | Responsibility | Inputs | Outputs | Where in the notebook / evidence |
|---|---|---|---|---|
| Training data loader | Read labeled competition rows. | `Track 1 Training Dataset.csv` in notebook working directory. | Training DataFrame including `energy_usage`. | `track1_energy_solution.ipynb`, input cell `ede18b3a` (filename constants and `pd.read_csv`). |
| Test data loader (training workflow) | Read competition test features for adaptation and final predictions. | `Track 1 Testing Dataset.csv` in notebook working directory. | Test feature DataFrame. | `track1_energy_solution.ipynb`, input cell `ede18b3a`. |
| Stage 1: Data Cleaning | Coerce numeric inputs and mark out-of-range values as missing; normalize day/building strings. | Train/test feature DataFrames. | Sanitized DataFrames. | `prediction_notebook.ipynb`, Toolkit 1/5, cell `9efaaa82` (`sanitize`); training stage name and cleaning scope also in README, “Five-Stage Pipeline.” |
| Stage 2: Regime Detection | Estimate how test-like data is from schedule-model residuals, then derive `f`; inference defaults to test-like when there is too little evidence. | Sanitized features; observed occupancy/previous-usage feature values. | Regime statistic, evidence count, `f` in `[0,1]`. | `prediction_notebook.ipynb`, Toolkit 4/5, cell `948bddca` (`regime_statistic`, `regime_weight`); invoked from Toolkit 5/5, cell `afa18a76`. |
| Stage 3: Adaptive Gap Imputation | Fill missing numeric inputs. Blend test-adapted imputers (two LightGBMs and a small MLP) with a train-only LightGBM according to `f`. The adaptation uses test input features only, not `energy_usage` labels. | Train input columns, unlabeled test input columns during training, current rows to impute, `f`. | Imputed features. | `prediction_notebook.ipynb`, Toolkit 3/5, cell `6b4f5d04` (`fit_imputers`, `impute`, `MEMBERS`); the caller is Toolkit 5/5, cell `afa18a76`. |
| Stage 4: Pooled Ridge Regression | Predict energy using a model per building type, smooth daily/seasonal features, and building-specific intercept columns; fallback logic handles unseen buildings/types. | Imputed inputs and fitted Ridge bundle. | Base predictions; fitted Ridge models in the training workflow. | `prediction_notebook.ipynb`, Toolkit 2/5, cell `defac36a` (`smooth_time`, `fit_ridge_models`, `predict_ridge_models`); called in Toolkit 5/5, cell `afa18a76`. |
| Stage 5: Calibration | For rows that had missing inputs, adjust the imputed-feature prediction relative to a linear guess. The adjustment strength is `1 + s_extra × f`, then predictions are clipped to the training-derived target range. | Ridge predictions, original missingness mask, linear-guess output, `f`, calibration setting. | Calibrated predictions. | `prediction_notebook.ipynb`, Toolkit 5/5, cell `afa18a76` (`predict_energy`, `S_EXTRA`). The README describes test-like correction scaling in “Five-Stage Pipeline.” |
| Model-bundle persistence | Save the fitted predictor bundle for later use. The inference notebook expects `model.pkl`; it does not train or create that file. | Fitted model, imputer and regime-detector bundle. | `model.pkl`. | Model contents are assembled by `fit_bundle` in `prediction_notebook.ipynb`, Toolkit 5/5, cell `afa18a76`; loading is in cell `637a4998`. Actual training-notebook serialization cell: **not verified**. README “Reproduction” says the training workflow generates `model.pkl` (~25.8 MB). |
| Inference input loader | Load new test features in the input row order. | `DATATHON_INPUT_PATH`, or local default `test.csv`; expected feature columns are described in opening markdown. | Input DataFrame. | `prediction_notebook.ipynb`, markdown cell `c6897271` and code cell `637a4998`. |
| Inference output writer | Write one prediction per input row, preserving order, with a single `prediction` column. | Calibrated prediction vector. | `DATATHON_OUTPUT_PATH`, or `predictions.csv`. | `prediction_notebook.ipynb`, cell `68de1b48`. |
| Evaluation: complete-row CV | Report model comparisons using five folds on complete rows. Kept separate from the final test prediction path. | Complete labeled training rows. | Cross-validation metrics. | README, “Complete-Row 5-Fold Cross-Validation”; exact training-notebook cell/section **not verified**. |
| Evaluation: stress tests | Assess behavior at higher missingness and on unseen/extreme inputs. | Evaluation rows and simulated conditions. | Stress-test results. | README, “Stress Tests & Limitations”; exact training-notebook cell/section **not verified**. |

## Supporting repository files

The README lists `requirements.txt`, a technical report and finals deck under `docs/`, and `assets/Analysis Figure.png`. These support dependency installation, project documentation, and results presentation; they are not runtime pipeline stages. The README's repository-structure section is the source for this inventory.

## Non-functional requirements

- **Modularity:** The five named stages provide understandable conceptual boundaries; the notebooks still colocate orchestration and implementation.
- **Testability:** The README reports complete-row 5-fold CV and stress tests; independent unit-test coverage for each stage is not established here.
- **Reproducibility:** The notebooks specify seeds in key model routines and the README reports deterministic predictions; reproduce by using the matching input data, dependencies, and saved bundle.
- **Robustness to missing data:** Sanitization, missing-pattern-specific imputation, gap-row correction, and reported stress tests directly target incomplete or invalid features.
- **Maintainability:** Named toolkit sections and an explicit inference contract help readers, while copied toolkit code and notebook-shared state create drift and coupling risks.

## Limitations

1. **Notebook/shared-state coupling:** training and inference logic is organized in notebook cells, and the inference notebook says its toolkit was copied from the training notebook. Changes can drift between copies unless kept synchronized.
2. **Test-feature dependency:** test-adapted imputers require unlabeled test features during fitting; without access to those features, the adapted component cannot be reproduced as designed.

## References

- [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb): initial loader cell `ede18b3a`.
- [`prediction_notebook.ipynb`](../prediction_notebook.ipynb): opening contract `c6897271`; toolkit cells `9efaaa82`, `defac36a`, `6b4f5d04`, `948bddca`, `afa18a76`; model/input loader `637a4998`; output writer `68de1b48`.
- [`README.md`](../README.md): “Five-Stage Pipeline,” “Complete-Row 5-Fold Cross-Validation,” “Stress Tests & Limitations,” “Repository Structure,” and “Reproduction.”
