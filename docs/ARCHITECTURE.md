# Smart Campus Energy Prediction — Architecture

**NTU DATATHON 2026 · Team ALT-F4**

## Scope and evidence

The repository contains one executable notebook: [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb). The notebook is an offline, batch-oriented ML workflow comprising EDA, quality checks, feature engineering, training, validation, missingness simulation, final fitting, artifact persistence, reload verification, and robustness demonstrations.

The README describes the same five-stage methodology and summarizes complete-row 5-fold cross-validation, missing-value robustness, stress tests, public leaderboard results, and output artifacts. The technical report and finals deck are supporting documentation: [`Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`](Alt%20F4%20Technical%20Report%20%28Smart%20Campus%20Energy%20Prediction%29.pdf) and [`Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`](Alt%20F4%20Finals%20Deck%20Smart%20Campus%20Energy%20Prediction.pdf).

The raw competition files, `Track 1 Training Dataset.csv` and `Track 1 Testing Dataset.csv`, are not committed. Cell `ede18b3a` reads them from the working directory and invokes the Colab upload fallback if missing. The notebook generates `predictions.csv` and `model.pkl`; these are generated artifacts and are not committed to the repository.

## Architecture style

This is **batch sequential (data-flow style), a close relative of pipe-and-filter**. EDA and data-quality analysis inform the modeling flow; cleaned rows pass through five conceptual prediction stages, while validation and stress analysis branch off for evaluation. Final fitting writes a reusable model bundle and test predictions.

It deviates from pure pipe-and-filter in two ways:

1. **Shared control signal:** the regime detector computes mixing weight `f`; Stage 3 uses it to blend train-only and test-adapted imputers, and Stage 5 uses it to scale gap-row correction.
2. **Persisted artifacts and reload:** final fitting serializes the bundle to `model.pkl` and writes `predictions.csv`; the notebook reloads the model and checks prediction equality.

The process is offline and notebook-executed, with no server. Colab/Notebook widgets support exploration and presentation, not a deployed prediction UI.

## Diagram

```mermaid
flowchart LR
    train[(Raw training CSV<br/>Track 1 Training Dataset.csv)]
    test[(Raw test CSV<br/>Track 1 Testing Dataset.csv)]
    model[(model.pkl<br/>generated bundle)]
    predictions[(predictions.csv<br/>id + prediction)]

    eda["EDA and quality checks<br/>missingness, distributions, validity, regime shift"]
    clean["Stage 1: Data Cleaning<br/>sanitize invalid / impossible values"]
    regime["Stage 2: Regime Detection<br/>schedule residuals + regime weight"]
    f(("Mixing weight f"))
    impute["Stage 3: Adaptive Gap Imputation<br/>LightGBM x2 + MLP; train-only LightGBM"]
    ridge["Stage 4: Pooled Ridge Regression<br/>harmonic time + building intercepts"]
    calibrate["Stage 5: Calibration<br/>gap correction: p3 + (1 + s_extra × f) × (p - p3)"]
    fit["fit_bundle<br/>fit Ridge, linear-gap, imputer, schedule models"]
    reload["Reload check<br/>pickle.load + exact prediction equality"]
    cv["Complete-row 5-fold CV<br/>baselines, pooled Ridge, time-feature ablation"]
    gapEval["Gap-pattern simulation<br/>train-like and test-like held-out rows"]
    stress["Stress / robustness checks<br/>15% / 30% gaps, extremes, unseen building"]

    train -->|"training rows + target"| eda
    test -->|"test features"| eda
    eda -->|"raw train/test tables"| clean
    train -->|"labeled training rows"| fit
    test -->|"unlabeled test inputs"| fit
    clean -->|"sanitized rows"| regime
    clean -->|"sanitized features + gap mask"| impute
    regime -.->|"control f"| f
    f -.->|"imputer blend weight"| impute
    impute -->|"imputed features"| ridge
    ridge -->|"imputed prediction p and gap mask"| calibrate
    f -.->|"correction scale"| calibrate
    calibrate -->|"calibrated test predictions"| predictions

    regime -->|"schedule detector"| fit
    impute -->|"fitted imputers"| fit
    ridge -->|"fitted pooled and linear Ridge models"| fit
    calibrate -->|"calibration setting"| fit
    fit -->|"pickle.dump(bundle)"| model
    model -->|"pickle.load(bundle)"| reload
    predictions -->|"in-memory predictions for comparison"| reload

    train -->|"complete rows"| cv
    train -->|"held-out labeled rows"| gapEval
    test -->|"real gap-pattern frequencies / test-like inputs"| gapEval
    cv -->|"CV metrics"| stress
    gapEval -->|"extra-error comparisons"| stress

    classDef data fill:#e8f1fb,stroke:#336699,stroke-width:1px;
    classDef stage fill:#eaf5e9,stroke:#438443,stroke-width:1px;
    classDef control fill:#fff4d6,stroke:#ad7b00,stroke-width:1px;
    classDef evaluation fill:#f3eafa,stroke:#76519a,stroke-width:1px;

    class train,test,model,predictions data;
    class clean,regime,impute,ridge,calibrate,fit,reload stage;
    class f control;
    class eda,cv,gapEval,stress evaluation;
```

**Legend:** Solid arrows carry rows, fitted model components, predictions, or persisted artifacts. Dashed arrows carry the shared control value `f`. Cylinders denote CSV/artifact files; rounded rectangles denote processing, fitting, reload, or evaluation components. Evaluation components branch from data/results and do not lie on the final prediction path.

## Components

| Component | Responsibility | Inputs | Outputs | Evidence |
|---|---|---|---|---|
| Raw competition data loader | Load labeled train and test datasets; upload from Colab if either file is absent. | `Track 1 Training Dataset.csv`; `Track 1 Testing Dataset.csv`. | `train`, `test` DataFrames. | `track1_energy_solution.ipynb`, cell `ede18b3a`. |
| EDA and quality checks | Examine missingness, distributions, correlations, duplicates, valid ranges, building/type coverage, and unusual values. | Raw train/test DataFrames. | Diagnostic tables and charts. | Cells `8f83c131`, `0eaf08d9`, `2f7b4dd4`, `9f747c7c`; quality checks immediately following Section 1b in the notebook's cells. |
| Stage 1: Data Cleaning | Coerce numeric inputs, convert invalid/out-of-range values to missing, and normalize day/building strings. | Raw feature rows. | Sanitized rows with invalid values represented as missing. | Section 2 toolkit: imports/constants and `sanitize` definition cell. |
| Stage 2: Regime Detection | Fit schedule models, estimate standardized residual noise, and derive `f`; insufficient evidence defaults to test-like. | Sanitized schedule/weather/building features and observed occupancy/previous usage. | Schedule bundle, regime statistic, row count, `f`. | Regime detector section: `_sched_X`, `fit_schedule_models`, `regime_statistic`, `regime_weight` definitions. |
| Stage 3: Adaptive Gap Imputation | Fit missing-pattern imputers and blend public-test-adapted members with a train-only member using `f`; test adaptation uses input columns only. | Train inputs, test inputs without labels, current features, `f`. | Imputed features and fitted imputer bundle. | Imputer section: `MEMBERS`, `imputer_combos`, `fit_imputers`, `impute` definitions. |
| Stage 4: Pooled Ridge Regression | Fit/predict building-type pooled Ridge models with harmonic time features and building-specific intercepts; provide unseen-building fallbacks. | Imputed inputs and training target. | Fitted Ridge models and energy predictions. | Ridge/toolkit section: `smooth_time`, `bld_dummies`, `fit_ridge_models`, `predict_ridge_models`, `fit_full_ridge`, `predict_full_ridge` definitions. |
| Stage 5: Calibration | Apply the exact gap-row update `p[gap] = p3 + (1.0 + s_extra * f) * (p[gap] - p3)`, then clip to the target range. This scales the difference between the linear guess `p3` and the imputed Ridge prediction; it does not replace the prediction with `p3`. | Base predictions `p`, linear guess `p3`, gap-row mask, `f`, `s_extra`. | Calibrated predictions. | Predictor section: `S_EXTRA` and `predict_energy` definitions. |
| Complete-row 5-fold CV | Compare baseline predictions and pooled Ridge on complete training rows; compare dummy time features to smooth harmonics. | Complete labeled training rows. | RMSE, MAE, R² and ablation comparison. | Section 4 cells: `folds_c`, `report`, baseline/OOF Ridge loops, `time_dummies`, `abl` and `abl_df`. |
| Gap-pattern simulation | Hide test-like missing patterns in held-out complete rows and compare linear guesses, adapted/train-only imputers, and final adaptive predictions across train-like and test-like regimes. | Training rows, held-out rows, public-test gap-pattern frequencies, unlabeled test inputs. | Extra squared-error comparison table and plot. | Section 5 cells defining `real_patterns`, `simulate`, `folds_testlike`, `folds_trainlike`, `res_test`, and `res_train`. |
| Stress and robustness checks | Evaluate detector size sensitivity, 15%/30% input masking, unusual/invalid inputs, and unseen-building fallback. | Held-out or simulated rows and robustness scenarios. | Detector table, missingness stress metrics, finite predictions, unseen-building RMSE. | Section 5 detector/stress cells (`mask_rate`, `stress`); Section 7 robustness cases and unseen-building refit. |
| Final bundle fitter | Assemble building metadata, target range, full and gap-pattern Ridge models, imputers, schedule models, and calibration setting. | Full labeled training DataFrame and test input DataFrame. | In-memory fitted bundle. | Section 6 final fit cell: `bundle = fit_bundle(train, test, compress=True)`. |
| Model persistence | Serialize the fitted bundle for reuse. | Final bundle. | `model.pkl`. | Section 6 cell containing `pickle.dump(bundle, f)` and file-size report. |
| Prediction writer | Apply the final bundle to the public test set and create the competition submission. | Test DataFrame and final bundle. | `predictions.csv` with `id` and `prediction`. | Section 6 final-fit cell: `predict_energy`, submission construction, validation assertions, and `submission.to_csv`. |
| Reload check | Reload the persisted bundle and verify predictions exactly match the in-memory output. | `model.pkl`, test features, original predictions. | Exact-equality assertion and deterministic reproduction message. | Section 6 reload cell: `pickle.load`, `del bundle`, `np.array_equal` assertion. |

## Supporting files

- `README.md`: methodology, evaluation summary, reproduction instructions, repository inventory, and sustainability impact.
- `requirements.txt`: Python dependencies.
- `assets/Analysis Figure.png`: regime-shift, model-comparison, and missing-value-cost summary.
- `docs/Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`: technical proposal/report.
- `docs/Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`: presentation deck.
- `LICENSE`: MIT license.
- Raw competition CSVs: required inputs, not committed to the repository.
- `model.pkl` and `predictions.csv`: generated outputs, not committed to the repository.

## Non-functional requirements

- **Modularity:** named functions and sections separate cleaning, regime detection, imputation, regression, calibration, evaluation, and artifact management, while sharing notebook state.
- **Testability:** complete-row CV, gap-pattern simulation, missingness stress tests, unseen-building checks, and exact reload equality provide complementary validation.
- **Reproducibility:** fixed seeds, persisted model contents, and exact prediction equality after reload support deterministic reproduction, provided the raw CSVs and dependencies are available.
- **Robustness to missing data:** sanitization, missing-pattern-specific imputation, train/test regime blending, and calibrated gap-row corrections explicitly handle missing or invalid values.
- **Maintainability:** named stages, clear sections, and supporting documentation aid comprehension; shared notebook state and sequential execution make out-of-order runs a risk.

## Limitations

1. **Notebook/shared-state coupling:** stages are conceptually separated but share one notebook's state; execution order and existing variables matter.
2. **Test-adaptation dependency:** test-adapted imputers require unlabeled test feature distributions and cannot guarantee performance under regimes not represented by available data.
3. **External input dependency, generated artifacts:** only the raw competition CSVs are external prerequisites. The notebook generates `model.pkl` with `pickle.dump`, reloads it in the same notebook, and generates `predictions.csv`; neither generated artifact is committed to the repository.
4. **Regime uncertainty:** stress checks cover selected missingness rates and unusual cases but cannot guarantee behavior for all unseen noise regimes, extreme inputs, or novel building types.

## References

- [`track1_energy_solution.ipynb`](../track1_energy_solution.ipynb): input cell `ede18b3a`; EDA cells `8f83c131`, `0eaf08d9`, `2f7b4dd4`, `9f747c7c`; Sections 2–7 for toolkit, regime-shift analysis, CV, gap simulation, final fitting, persistence, reload, and robustness.
- [`README.md`](../README.md): five-stage method, results/evaluation, repository structure, and reproduction.
- [`Alt F4 Technical Report (Smart Campus Energy Prediction).pdf`](Alt%20F4%20Technical%20Report%20%28Smart%20Campus%20Energy%20Prediction%29.pdf): technical report.
- [`Alt F4 Finals Deck Smart Campus Energy Prediction.pdf`](Alt%20F4%20Finals%20Deck%20Smart%20Campus%20Energy%20Prediction.pdf): finals deck.
