# Smart Campus Energy Prediction — Architecture

**NTU DATATHON 2026 · Team ALT-F4**

## Scope and evidence

The repository contains one executable notebook: [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb). The notebook is an offline, batch-oriented ML experiment and prediction pipeline; it combines EDA, quality checks, feature engineering, training, validation, missingness simulation, final fitting, artifact persistence, reload verification, and robustness demonstrations.

The README describes the same five-stage methodology and reports complete-row 5-fold cross-validation, missing-value robustness, stress tests, public leaderboard results, and saved artifacts. The technical report is supporting project documentation: [`Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`](Alt%20F4%20Technical%20Report%20%28Smart%20Campus%20Energy%20Prediction%29.pdf) and [`Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`](Alt%20F4%20Finals%20Deck%20Smart%20Campus%20Energy%20Prediction.pdf). The architecture below is grounded in the notebook's executable sections and the README's methodology and outputs.

The competition CSVs are **not stored in the repository**. The notebook loads `Track 1 Training Dataset.csv` and `Track 1 Testing Dataset.csv` in cell `ede18b3a`. If they are absent in Google Colab, that cell offers the notebook file-upload widget. The notebook's final executed workflow writes `predictions.csv`, serializes `model.pkl`, reloads the serialized bundle, and verifies that reloaded predictions equal the in-memory predictions exactly.

## Architecture style

This is a **batch-sequential architecture**, implemented as a **pipe-and-filter variant**:

- EDA and quality checks produce evidence about the training/test regimes.
- The five prediction stages execute sequentially on labeled or unlabeled feature rows.
- Validation, missingness simulation, stress tests, and robustness checks run as separate branches from the normal prediction path.
- Final fitting produces a persisted model bundle and test predictions as offline artifacts.

It deviates from pure pipe-and-filter in two principal ways:

1. **Shared control signal:** the regime detector computes the mixing weight `f`. Stage 3 uses `f` to blend train-only and test-adapted imputers, while Stage 5 uses `f` to scale gap-row correction.
2. **Persisted state:** the notebook serializes the final fitted bundle to `model.pkl` and writes `predictions.csv`. The bundle is reloaded and checked within the same notebook rather than sent through a separate runtime service.

The notebook may run in Google Colab, but it has no UI or server architecture: there are exploratory widgets and data displays, but prediction is a batch notebook execution.

## Diagram

```mermaid
flowchart LR
    train[(Raw training CSV<br/>Track 1 Training Dataset.csv)]
    test[(Raw test CSV<br/>Track 1 Testing Dataset.csv)]

    clean["Stage 1: Data Cleaning<br/>sanitize invalid / impossible values"]
    regime["Stage 2: Regime Detection<br/>schedule residuals + regime weight"]
    f(("Mixing weight f"))
    impute["Stage 3: Adaptive Gap Imputation<br/>LightGBM x2 + MLP; train-only LightGBM"]
    ridge["Stage 4: Pooled Ridge Regression<br/>harmonic time + building intercepts"]
    calibrate["Stage 5: Calibration<br/>gap correction scaled by 1 + s_extra × f"]

    model[(model.pkl<br/>serialized fitted bundle)]
    output[(predictions.csv<br/>id + prediction)]

    cv["Evaluation: 5-fold CV<br/>complete training rows"]
    gapEval["Gap simulation<br/>real missingness patterns"]
    stress["Stress tests<br/>15% / 30% gaps, extremes, unseen building"]

    train -->|"labeled feature / target rows"| clean
    test -->|"test feature rows"| clean
    clean -->|"sanitized training and test features"| regime
    regime -.->|"control signal f"| f
    clean -->|"sanitized features + missingness mask"| impute
    f -.->|"blend train-only and adapted imputers"| impute
    impute -->|"imputed features"| ridge
    ridge -->|"base predictions + gap-row mask"| calibrate
    f -.->|"gap-row correction scaling"| calibrate
    calibrate -->|"calibrated test predictions"| output
    ridge -->|"Ridge, imputer, regime, and metadata bundle"| model

    train -->|"complete labeled rows"| cv
    train -->|"held-out complete rows + gap patterns"| gapEval
    test -->|"test-like stress scenarios"| gapEval
    gapEval -->|"15% / 30% missingness scenarios"| stress

    classDef data fill:#e8f1fb,stroke:#336699,stroke-width:1px;
    classDef stage fill:#eaf5e9,stroke:#438443,stroke-width:1px;
    classDef control fill:#fff4d6,stroke:#ad7b00,stroke-width:1px;
    classDef evaluation fill:#f3eafa,stroke:#76519a,stroke-width:1px;

    class train,test,model,output data;
    class clean,regime,impute,ridge,calibrate stage;
    class f control;
    class cv,gapEval,stress evaluation;
```

**Legend:** Solid arrows carry data or persisted artifacts. Dashed arrows carry the shared control signal `f`. Cylinders represent CSV or serialized artifacts. Rounded rectangles are notebook stages or evaluation components. The CV, gap, and stress branches are evaluation-only and do not sit on the normal prediction flow.

## Components

| Component | Responsibility | Inputs | Outputs | Evidence |
|---|---|---|---|---|
| Raw competition data loader | Read training and test datasets and expose a Colab upload fallback. | `Track 1 Training Dataset.csv`; `Track 1 Testing Dataset.csv`. | `train` and `test` DataFrames. | `track1_energy_solution.ipynb`, cell `ede18b3a`. |
| EDA and quality checks | Quantify missingness, distributions, correlations, duplicates, invalid values, building coverage, and regime shift. | Raw train/test DataFrames. | Diagnostic tables and charts; cleaned analysis evidence. | `track1_energy_solution.ipynb`, cells `783b176c`, `8f83c131`, `1bc3c0c5`, `0eaf08d9`, `2f7b4dd4`, `9f747c7c`, and subsequent quality-check cells. |
| Stage 1: Data Cleaning | Coerce unusable numeric values to missing, flag out-of-range values, and normalize categories. | Raw training/test feature rows. | Sanitized DataFrame without invalid numeric or timestamp values. | `track1_energy_solution.ipynb`, Section 2 toolkit: `sanitize` and its initial imports/constants cell. |
| Stage 2: Regime Detection | Fit schedule models on training data, estimate residual noise, and derive mixing weight `f`. | Sanitized rows and schedule features. | Regime statistic, usable-row count, `f` in `[0,1]`. | `track1_energy_solution.ipynb`, `_sched_X`, `fit_schedule_models`, `regime_statistic`, and `regime_weight` in the regime-detector section. |
| Stage 3: Adaptive Gap Imputation | Fit missing-input models from observed inputs and blend test-adapted members with a train-only member according to `f`. Test-adapted fitting uses test input features only; no test `energy_usage` is available or used. | Train inputs, public test inputs, missingness mask, `f`. | Complete imputed feature rows. | `track1_energy_solution.ipynb`, `MEMBERS`, `fit_imputers`, and `impute` in the imputation section. |
| Stage 4: Pooled Ridge Regression | Use harmonic time features, building-type pooled slopes, and building-specific intercept fallback behavior to predict energy. | Imputed features and labeled training targets for fitting. | Ridge predictions and fitted bundle models. | `track1_energy_solution.ipynb`, `smooth_time`, `bld_dummies`, `fit_ridge_models`, `predict_ridge_models`, `fit_full_ridge`, and `predict_full_ridge`. |
| Stage 5: Calibration | Replace linear-guess energy estimates on gap rows with imputed-prediction corrections at strength `1 + 0.15 × f`, then clip to the bundle target range. | Ridge prediction, linear guess, original gap mask, `f`, `s_extra`. | Calibrated gap-row predictions. | `track1_energy_solution.ipynb`, `predict_energy` and `S_EXTRA = 0.15`; README's five-stage methodology. |
| Complete-row 5-fold CV branch | Compare baselines and pooled Ridge on complete training rows without using gap-row rows in the primary model comparison. | Complete training rows. | RMSE, MAE, R² and ablation results. | `track1_energy_solution.ipynb`, Section 4 (`folds_c`, `report`, `oof_full`, dummy-versus-harmonic ablation). |
| Gap-pattern simulation branch | Hide real missingness patterns in held-out train/test-like rows and compare linear guessing, adapted imputers, train-only imputers, and final adaptive prediction. | Complete held-out rows and public-test missing-pattern frequencies. | Extra squared error by regime and method. | `track1_energy_solution.ipynb`, Section 5, `simulate`, `res_test`, `res_train`, and `gap_patterns`. |
| Stress-test branch | Test detector reliability, 15%/30% missingness per column, unusual and extreme inputs, and unseen buildings. | Held-out/synthetic rows and robustness cases. | Stress tables and RMSE/finite-output checks. | `track1_energy_solution.ipynb`, detector subset test, `mask_rate` stress test, and robustness/unseen-building sections. |
| Final bundle fitter | Assemble buildings, building-type maps, Ridge models, linear-gap models, imputer models, schedule models, target range, and calibration setting. | All training labels and public test input features. | In-memory fitted bundle. | `track1_energy_solution.ipynb`, `fit_bundle(train, test, compress=True)` in Section 6. |
| Model artifact | Serialize the fitted bundle for reuse outside the training execution. | Final fitted bundle. | `model.pkl`. | `track1_energy_solution.ipynb`, `pickle.dump(bundle, f)` in Section 6; README Reproduction. |
| Prediction writer | Generate one test prediction per input row and persist a two-column submission. | Final bundle and test feature DataFrame. | `predictions.csv` with `id` and `prediction`; 3,000 rows in the competition dataset. | `track1_energy_solution.ipynb`, `submission.to_csv("predictions.csv", index=False)` in Section 6. |
| Artifact reload check | Reload `model.pkl` and repeat prediction to verify deterministic reproduction. | Serialized bundle and test features. | Exact equality of reloaded predictions and in-memory predictions. | `track1_energy_solution.ipynb`, `pickle.load`, reload assertion, and print output in Section 6. |

## Supporting files

- `README.md`: methodology, headline results, reproduction instructions, repository inventory, and real-world impact.
- `requirements.txt`: Python dependencies for notebook execution.
- `assets/Analysis Figure.png`: regime shift, model-comparison, and missing-value-cost summary.
- `docs/Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`: technical proposal/report supporting the project narrative.
- `docs/Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`: final-round presentation.
- `LICENSE`: MIT license.
- Competition CSV files: referenced by the notebook but not committed to the repository.

## Non-functional requirements

- **Modularity:** the notebook isolates cleaning, Ridge, imputation, regime, calibration, evaluation, and bundle-fitting functions, but they share notebook state and execute sequentially.
- **Testability:** 5-fold complete-row CV, gap-pattern simulation, 15%/30% missingness stress tests, unseen-building checks, and reload assertions support validation.
- **Reproducibility:** fixed seeds, serialized bundle state, deterministic prediction code, and reload equality support exact reproduction; raw CSV availability remains a required external prerequisite.
- **Robustness to missing data:** sanitization, missing-pattern imputers, test-adapted/train-only blending, and gap-row correction address missing and invalid inputs.
- **Maintainability:** named stages and toolkit functions make the system readable, while notebook-global variables and sequential cell execution can make it sensitive to out-of-order or partial execution.

## Limitations

1. **Notebook/shared-state coupling:** all stages use shared Python variables and must run from the beginning or in the intended environment order; conceptual stage boundaries do not provide process isolation.
2. **Test-adaptation dependency:** test-adapted imputers depend on access to unlabeled test feature distributions and cannot guarantee performance under regimes not represented by available data.
3. **External artifact/data prerequisites:** raw competition CSVs and `model.pkl` are external to the repository, so a fresh execution cannot independently generate and immediately reload the complete solution without supplying those inputs.
4. **High-missingness and extreme-regime uncertainty:** stress tests show graceful degradation, but unseen noise, extreme inputs, or novel building types remain extrapolation conditions that cannot be guaranteed.

## References

- [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb): one notebook containing EDA, quality checks, all toolkit functions, CV, gap simulation, stress tests, final fit, artifact persistence, reload verification, and robustness checks.
- [`README.md`](../README.md): methodology, evaluation highlights, results, and reproduction instructions.
- [`Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`](Alt%20F4%20Technical%20Report%20%28Smart%20Campus%20Energy%20Prediction%29.pdf): technical report.
- [`Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`](Alt%20F4%20Finals%20Deck%20Smart%20Campus%20Energy%20Prediction.pdf): final-round presentation.
