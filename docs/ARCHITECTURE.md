# Smart Campus Energy Prediction — Architecture

**NTU DATATHON 2026 · Team ALT-F4**

## Scope and evidence

The repository contains one notebook, [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb). The architecture described here is the code in that notebook, with its documented execution path distinguished from functions that are merely defined.

The notebook's prediction path reads `DATATHON_INPUT_PATH` or defaults to `test.csv`, loads `model.pkl`, calls `predict_energy`, and writes `DATATHON_OUTPUT_PATH` or defaults to `predictions.csv` (cells `637a4998`, `68de1b48`). The opening markdown cell (`c6897271`) describes the input feature columns and says no training happens in this execution.

The notebook defines a `fit_bundle(train, test_inputs, ...)` function (cell `afa18a76`), but the shown execution cells do not call it or serialize a bundle. The code calls `pickle.load` on `model.pkl` (cell `637a4998`); it contains no matching `pickle.dump` or other model-save operation. The README says running `track1_energy_solution.ipynb` trains and saves `model.pkl` and `predictions.csv` (“Reproduction”), but that training-and-save behavior has no matching execution cell in the notebook source described here.

The notebook uses `KFold(5)` inside `fit_schedule_models` to generate out-of-fold schedule-model residuals for regime statistics (cell `948bddca`). This is not the README's reported complete-row five-fold model-comparison evaluation. No missingness/extreme-input stress-test execution code appears in the notebook source. Those README evaluation claims are described in README; no matching cell found.

## Architecture style

This is an **offline, notebook-based batch-sequential architecture**, a **pipe-and-filter variant**. In the prediction path, the input DataFrame passes through five conceptual stages: cleaning, regime detection, adaptive gap imputation, pooled Ridge prediction, and calibration.

It deviates from pure pipe-and-filter in two ways:

1. **Shared control signal:** Stage 2 computes a regime statistic and mixing weight `f`. Stage 3 uses `f` to mix train-only and test-adapted imputers; Stage 5 uses it to scale correction for gap rows (cell `afa18a76`).
2. **Persisted artifact:** the same notebook's prediction phase reloads the pre-existing `model.pkl` bundle (cell `637a4998`). In the source, this is a consumed artifact, not one created by the executed workflow.

The notebook describes a no-training prediction execution in its opening markdown cell (`c6897271`). Its input and output are local files/environment-configured paths, not a UI or server.

## Diagram

```mermaid
flowchart LR
    input[(Test feature CSV<br/>DATATHON_INPUT_PATH or test.csv)]
    model[(model.pkl<br/>pre-existing fitted bundle)]

    clean["Stage 1: Data Cleaning<br/>sanitize invalid / impossible values"]
    regime["Stage 2: Regime Detection<br/>schedule-model residual statistic"]
    f(("Mixing weight f"))
    impute["Stage 3: Adaptive Gap Imputation<br/>test-adapted LightGBM x2 + MLP<br/>blended with train-only LightGBM"]
    ridge["Stage 4: Pooled Ridge Regression<br/>building-type models + building intercepts<br/>smooth daily / seasonal harmonics"]
    calibrate["Stage 5: Calibration<br/>gap correction: 1 + s_extra × f"]
    output[(predictions.csv<br/>one prediction column)]

    input -->|"feature rows; preserve input order"| clean
    model -->|"reload in same notebook: fitted bundle"| regime
    clean -->|"sanitized features"| regime
    clean -->|"sanitized rows and missingness mask"| impute
    regime -.->|"control signal f"| f
    f -.->|"imputer blend weight"| impute
    impute -->|"imputed features"| ridge
    ridge -->|"Ridge predictions and gap-row predictions"| calibrate
    f -.->|"gap-row correction scaling"| calibrate
    calibrate -->|"calibrated predictions"| output

    classDef data fill:#e8f1fb,stroke:#336699,stroke-width:1px;
    classDef stage fill:#eaf5e9,stroke:#438443,stroke-width:1px;
    classDef control fill:#fff4d6,stroke:#ad7b00,stroke-width:1px;
    class input,model,output data;
    class clean,regime,impute,ridge,calibrate stage;
    class f control;
```

**Legend:** Solid arrows carry feature rows, predictions, or the loaded model bundle. Dashed arrows carry the shared control value `f`. Cylinders represent input or persisted artifacts; rounded rectangles represent processing stages; the circle represents the control signal. The notebook's KFold use is internal to regime-detector residual estimation, not a separate evaluation branch. The README's complete-row CV and stress-test activities have no matching notebook cells and are not drawn as implemented components.

## Components

| Component | Responsibility | Inputs | Outputs | Evidence |
|---|---|---|---|---|
| Prediction input loader | Read prediction features from an environment-selected path or local default. | `DATATHON_INPUT_PATH`, or `test.csv`; expected feature columns are stated in the notebook introduction. | Input DataFrame. | `track1_energy_solution.ipynb`, markdown cell `c6897271`; code cell `637a4998`. |
| Model bundle loader | Load the already serialized fitted bundle for prediction. | `model.pkl` in the current directory. | Loaded bundle containing predictor state. | `track1_energy_solution.ipynb`, cell `637a4998` (`pickle.load`). |
| Stage 1: Data Cleaning | Coerce numeric features, map out-of-range values to missing, and normalize day/building strings. | Input feature DataFrame. | Sanitized DataFrame. | `track1_energy_solution.ipynb`, Toolkit 1/5, cell `9efaaa82` (`sanitize`). |
| Stage 2: Regime Detection | Estimate how test-like the observed features are and calculate `f`; when evidence is insufficient, default to test-like. | Sanitized rows, loaded schedule detector and its residual scales. | Regime statistic, evidence count, `f`. | `track1_energy_solution.ipynb`, Toolkit 4/5, cell `948bddca`; called by `predict_energy` in cell `afa18a76`. |
| Stage 3: Adaptive Gap Imputation | Fill missing numeric inputs using a blend of test-adapted LightGBM/MLP models and a train-only LightGBM, controlled by `f`. Adapted models are fit from input features only, not energy target labels. | Sanitized rows, imputer bundle, `f`. | Imputed features. | `track1_energy_solution.ipynb`, Toolkit 3/5, cell `6b4f5d04`; called by cell `afa18a76`. |
| Stage 4: Pooled Ridge Regression | Predict energy from imputed inputs using building-type-specific Ridge models, smooth time features, and building intercepts. | Imputed features and Ridge models from the loaded bundle. | Base energy predictions. | `track1_energy_solution.ipynb`, Toolkit 2/5, cell `defac36a`; called by cell `afa18a76`. |
| Stage 5: Calibration | For gap rows, adjust the imputed prediction relative to a linear-guess prediction with strength `1 + s_extra × f`; clip to the bundle's target range. | Ridge outputs, original gap mask, linear-guess models, `f`, calibration setting. | Calibrated predictions. | `track1_energy_solution.ipynb`, Toolkit 5/5, cell `afa18a76` (`predict_energy`, `S_EXTRA`). |
| Prediction output writer | Write one prediction per input row, maintaining order. | Prediction vector. | `DATATHON_OUTPUT_PATH`, or `predictions.csv`, with column `prediction`. | `track1_energy_solution.ipynb`, cell `68de1b48`. |
| Bundle-fitting function (defined, not invoked in prediction execution) | Assemble building metadata, Ridge models, imputer models, schedule detector, and target range into a bundle. | Training DataFrame and test input DataFrame. | In-memory bundle. | `track1_energy_solution.ipynb`, Toolkit 5/5, cell `afa18a76` (`fit_bundle` definition). No call to this function appears in the notebook's execution cells. |
| Model serialization | Persist a fitted bundle as `model.pkl`. | Would require a fitted bundle. | `model.pkl`. | README “Reproduction” describes this; no matching serialization cell found in `track1_energy_solution.ipynb`. |
| Complete-row 5-fold model evaluation | Compare candidate models on complete rows. | Complete labeled training rows. | Metrics reported in README. | Described in README; no matching cell found. `KFold(5)` in cell `948bddca` is used for schedule-model out-of-fold residuals, not this evaluation. |
| Stress tests | Test robustness under higher missingness and unseen/extreme inputs. | Evaluation data and simulated conditions. | Stress-test results reported in README. | Described in README; no matching cell found. |

## Supporting files

The README's repository-structure section lists `requirements.txt`, a technical report and finals deck in `docs/`, and `assets/Analysis Figure.png`. These are dependencies, documentation, and results collateral; they are not executable pipeline components. README also describes the raw competition datasets as not included in the repository. The notebook's executed prediction input path is `DATATHON_INPUT_PATH` or `test.csv` (cell `637a4998`); no code in that cell reads `Track 1 Training Dataset.csv` or `Track 1 Testing Dataset.csv`.

## Non-functional requirements

- **Modularity:** Five clearly named processing concepts make the flow understandable, though implementation and orchestration are colocated in notebook cells.
- **Testability:** `KFold(5)` supports out-of-fold residual estimation for the regime detector; the README's complete-row model CV and stress tests have no matching notebook execution cells.
- **Reproducibility:** Model routines set random seeds in the relevant code; the prediction phase relies on a compatible pre-existing `model.pkl` and input file.
- **Robustness to missing data:** Sanitization, missing-pattern imputers, and gap-row correction explicitly address missing or invalid values.
- **Maintainability:** Toolkit sections and named stage functions aid navigation, while shared notebook state and coupled `f` behavior make changes harder to isolate.

## Limitations

1. **Single-notebook state:** stages are separated conceptually but share one notebook's state; execution order and existing variables/bundle contents matter.
2. **External fitted artifact and feature dependency:** prediction requires a compatible pre-existing `model.pkl`; test-adapted imputation also depends on access to unlabeled test features during fitting. The notebook defines bundle fitting but does not execute or serialize it in the prediction path.

## References

- [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb): introduction `c6897271`; Toolkit 1/5 `9efaaa82`; Toolkit 2/5 `defac36a`; Toolkit 3/5 `6b4f5d04`; Toolkit 4/5 `948bddca`; Toolkit 5/5 `afa18a76`; model/input loader `637a4998`; prediction writer `68de1b48`.
- [`README.md`](../README.md): “Five-Stage Pipeline,” “Complete-Row 5-Fold Cross-Validation,” “Stress Tests & Limitations,” “Repository Structure,” and “Reproduction.”
