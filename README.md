# IEMS 469 - Assignment 4: AutoML

**GitHub username:** Eddiesg666  
**Repository:** `IEMS469-Assignment4`  
**Deadline:** December 11, 2026, 5:00 PM Central.

## Status of included artifacts — VERIFIED on your instructor-provided TWO `.npy` files

- **Dataset issue resolved:** the actual instructor-provided Assignment 3 files are named `train_data.npy` and `test_data.npy`, not four standalone feature/label files. Each is an object array of dictionaries containing both `images` and `labels`. The train file holds 100 writers / 31,825 records (62 classes); test file has 3,621 examples. As Assignment 4 specifies **digits only**, use label indices `0..9`: 9,517 development images, 1,049 held-out test images, and a stratified 80/20 development split (7,614 train / 1,903 validation).
- **Critical verification:** independently processing your newly uploaded TWO course `.npy` files reproduces the **exact same SHA256 training-data fingerprint** (`8267a8f03ed9c7673d8737eef2683d0e4310e67a42319f34afc1d72945bfd993`) as the included GA run. **Do not rerun GA**; its existing metrics, training weights, logs and test result remain valid.
- The included `private_data` is exactly that verified digit subset. Files `train_data.npy` and `test_data.npy` themselves are deliberately **not redistributed** in the ZIP or on GitHub.
- `runs/ga/`: completed, 8 generations, population 8; last-generation winner **B=71, ReLU**, validation macro-F1 **0.96742**, held-out test macro-F1 **0.9728** (17 full-data epochs).
- All 21 automated tests pass; separately measured controls include true vs shuffled labels, independent F1, synthetic GA optimum, roulette, age selection and reproducibility.
- **Only real BO remains:** run `python search_bo.py` after dependencies install, then the BO final evaluation and report. BO requires the genuine linked `bayesian-optimization` package and was not run in this environment.

## Setup on Mac (Python 3.9)

```bash
cd "$HOME/Desktop/NU/2026fall/IEMS 469/iems469_assignment4"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`bayesian-optimization==2.0.4` is deliberately pinned to the documented Python-3.9-compatible API. Do not install an unrelated package named `bayes_opt`.

## Reproduce the digit-only dataset from the TWO official course files (optional)

Put your original `train_data.npy` and `test_data.npy` together inside `Assignment3-data/`. They already contain features and labels, grouped by writer. Run:

```bash
python data.py --source Assignment3-data --mode two --invert --out private_data
```

This filters to label indices `0..9`, keeps the separately held-out test examples isolated, and makes the same stratified train/validation split (seed 2026). **It should print the same SHA256 fingerprint as above.** If so, your GA results are reusable. You need not execute this step if using the verified `private_data` already included in the download.

**If** your instructor later provides the four files literally named `train X.npy`, `train y.npy`, `test X.npy`, and `test y.npy`, those are a different loader input. Use `python data.py --source Assignment4-data --mode four --out private_data`. If its fingerprint differs, both GA and BO searches must be rerun; never reuse results across different datasets.

## Verification and quantitative controls

```bash
python -m pytest -q tests/
python validate.py
python validate_bo.py
```

- `pytest` (21 tests): coding invariants, analytical F1 values, extreme B settings, roulette distributions, crossover and mutation, encoding, analytic learning and last-generation selection.
- `validate.py`: correct macro-F1 equals an independent `sklearn.metrics.f1_score` computation; population roulette samples track theory over 50,000 draws; a genetic algorithm recovers a known smooth artificial optimum; real-label training must decisively outperform deliberately shuffled-label training; runs with equal seed must match exactly; validation and training splits must be disjoint; the initial 10-class distribution and number of updates for extreme batch sizes are recorded.
- `validate_bo.py`: the **actual linked package** optimizes a synthetic objective with known optimum `(B=256, tanh)`; confirms categorical coverage, trial count and near-optimal selection. This requires `bayesian-optimization` to be installed.
- The tests and validation scripts never read the held-out test samples.

## Full searches - on the verified digit-only course dataset

```bash
python search_ga.py --population 8 --generations 8 --max-age 3 \
  --max-epochs 28 --min-epochs 10 --patience 5

python search_bo.py --init-points 5 --n-iter 12 \
  --max-epochs 28 --min-epochs 10 --patience 5
```

`search_ga.py` implements fitness-based roulette parent selection, exact 1-cut crossover on 12 binary bits, mutation, and age-bounded survivor selection. Activation aliases `(10,11) -> tanh` are explicitly documented. It selects the **best in the final population** as the prompt requests, not retrospectively the historically best.

`search_bo.py` uses the official package's `BayesianOptimization` Gaussian-process optimizer with continuous `log2_batch in [4,10]` and `activation_code in [0,2]`. A decoded configuration is always a valid integer `B in [16,1024]` and one of the three allowed activations. The three initial forced probes cover all three activations; five randomized proposals and twelve GP/acquisition proposals follow. BO logs all 20 raw probes, the decoded point, whether it had already been trained, and its validation F1. Repeated decoded points are served from a deterministic fitness cache; the held-out test is never read during either search.

**Fitness protocol:** flatten pixels -> Linear(784,128) -> selected ReLU/sigmoid/tanh -> Linear(128,10); mini-batch SGD with lr=0.12 and momentum=0.8. Compare macro-F1 with the same seeded initialization and stratified 80/20 split for each proposal. Run at most 28 training epochs, stop at a best-val-F1 plateau of 5 epochs after epoch 10, and restore the best-validation weights. `stopped_by_plateau` is logged, so a candidate hitting the cap is not misrepresented as formally converged.

### Retrain on train + validation; test ONCE for each selected algorithm

```bash
python finalize.py --method both
python plots.py
```

Each selected model is freshly initialized and trained on all development data (80%+20%) for its validation-selected best-epoch count, then evaluated on `test X.npy`, `test y.npy` with macro-F1. Results are stored in `runs/{ga,bo}/final.json` and training-epoch CSV files.

### Create the PDF report

```bash
python build_report.py --username Eddiesg666 --repo IEMS469-Assignment4 --final
```

Final mode requires BOTH completed optimizers, BOTH final held-out evaluations, passing quantitative validation, and the official four-array dataset. `build_report.py` enforces 10 pages at most, US Letter and 1-inch margins, with 12-point body and tables. Draft mode is always allowed:

```bash
python build_report.py --username Eddiesg666 --repo IEMS469-Assignment4
```

The report generator recognizes the verified two-file instructor dataset and does not require `--allow-derived`. It still requires completed GA and BO experiments, final tests and validation before producing a FINAL report.

## Output files

- `runs/ga/population.csv`, `runs/ga/progress.csv`, `runs/ga/selection.json`, `runs/ga/offspring_trace.json`
- `runs/bo/progress.csv`, `runs/bo/progress.json`, `runs/bo/selection.json`
- `runs/{ga,bo}/training_epochs.csv`, `runs/{ga,bo}/final.json`
- `runs/validation.json`, `runs/validation_bo.json`
- `runs/figures/` including required GA population fitness, required BO progress, both final training F1 curves and nonstandard search-age / diversity and BO decoded landscape figures.

## Public GitHub and privacy / integrity

Create a PUBLIC GitHub repository `https://github.com/Eddiesg666/IEMS469-Assignment4`. Push Python code, tests, requirements, README, report, validation output, logs and figures. **Do not upload** `private_data`, raw Canvas arrays, `.venv`, or large checkpoint files. The `.gitignore` excludes those. Inspect `git status` before committing.

## Method limitations and further study

This is a finite-budget AutoML experiment using one split and one neural-network training seed for controlled comparisons. The Bayesian GP works in a continuous surrogate domain and rounds B/activation to discrete settings; this can create duplicate candidates or a misleadingly smooth posterior. High macro-F1 on an image-wise stratified split does not prove generalization to unseen writers. Age-based GA survival intentionally may discard a good older solution. Given another three months, rerun at least 10-20 seeds, use matched SGD-update/computational budgets, try writer-disjoint validation, ablate GA operators/age caps, compare properly categorical BO kernels, and quantify performance uncertainty with paired repeated trials.

Bayesian optimization package: https://github.com/bayesian-optimization/BayesianOptimization
