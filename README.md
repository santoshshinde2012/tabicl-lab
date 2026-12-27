# TabICLv2 Lab

**TabICLv2, a tabular foundation model that predicts from training rows in context, benchmarked locally against XGBoost, LightGBM and linear models.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-blue.svg)](https://mypy-lang.org/)

## Overview

TabICLv2 treats a table as a context: it embeds columns, aggregates rows, and predicts test rows by attending over the labelled training rows, without gradient-based training on the new dataset. This repository walks through those three stages on a six-house example, studies why attention over long contexts needs log(n) scaling (QASSMax), and compares TabICLv2 with tuned and default gradient-boosted trees on public datasets.

Local benchmarking matters here because in-context models trade training for inference cost, and their strengths depend on dataset size, distribution shift and messy inputs. Every experiment saves its measured output to `results/*.json`, so the numbers below can be inspected and reproduced.

## Key Measured Results

Measured on an Apple M5 Max (18 cores, 36 GB RAM), with TabICLv2 on the Apple GPU (MPS) and tree models using 4 CPU threads; Python 3.12.13, `tabicl` 2.2.1, XGBoost 3.5.0 (see `results/00_machine.json`). Scores are means over the seeds stored in each result file.

| Experiment | What was measured | Result |
|---|---|---|
| QASSMax (`01_qassmax.json`) | Attention weight on the one matching row, 10 vs. 10,000 context rows | Standard softmax 0.6423 -> 0.0015; log(n)-scaled 0.9652 -> 0.9879 |
| Six houses (`01_qassmax.json`) | Leave-one-out RMSE on the six-house example | TabICLv2 2.115, XGBoost 3.979, from-scratch attention 3.999 |
| Cold start (`02_cold_start.json`) | California, test RMSE with 50 training rows | TabICLv2 0.7343, XGBoost tuned 0.9812, XGBoost default 1.0454, linear 0.7838 |
| Cold start (`02_cold_start.json`) | California, test RMSE with 2,000 training rows | TabICLv2 0.4678, XGBoost tuned 0.5372, XGBoost default 0.5736, linear 0.7019 |
| Cold start (`02_cold_start.json`) | Adult, test log loss with 2,000 training rows | TabICLv2 0.3183, XGBoost tuned 0.3224, linear 0.3329, XGBoost default 0.3776 |
| Benchmark (`03_benchmark.json`) | Breast cancer, log loss | TabICLv2 0.0851, linear 0.0885, XGBoost tuned 0.1321 |
| Benchmark (`03_benchmark.json`) | California (6,000 rows), RMSE | TabICLv2 0.4317, XGBoost tuned 0.4958, LightGBM default 0.5026, linear 0.6871 |
| Benchmark (`03_benchmark.json`) | Adult (6,000 rows), log loss | XGBoost tuned 0.3059, TabICLv2 0.3066, LightGBM default 0.3177 |
| Benchmark (`03_benchmark.json`) | Diabetes, RMSE | Linear 54.84, TabICLv2 55.39, XGBoost tuned 58.68 |
| Scaling (`04_scaling.json`) | Adult, 25,000 training rows, total time (mean of 2 repeats) | TabICLv2 22.10 s, XGBoost default 0.175 s |
| Scaling (`04_scaling.json`) | Adult, 25,000 training rows, log loss (mean of 2 repeats) | TabICLv2 0.2749, XGBoost default 0.2797 |
| Shift (`05_shift.json`) | Trend, RMSE beyond the training range | Linear 0.121, XGBoost default 16.758, TabICLv2 16.863 |
| Shift (`05_shift.json`) | California, RMSE on a random split vs. a north/south split | TabICLv2 0.408 vs. 2.002; XGBoost default 0.494 vs. 2.822; linear 0.703 vs. 1.485 |
| Robustness (`06_robustness.json`) | Adult log loss, as recorded -> 20 extra noise columns | TabICLv2 0.3052 -> 0.3073; XGBoost default 0.3463 -> 0.3972; linear 0.3265 -> 0.3296 |
| Robustness (`06_robustness.json`) | Adult log loss with 20% extra missing values | TabICLv2 0.3216, linear 0.3369, XGBoost default 0.3722 |

## Measured Result Snapshots

All charts below were drawn by `python -m poc figures` from the saved measurements in `results/*.json`.

### In-context prediction on six houses

![Attention weights on six sold houses and three predictions for a new house](figures/in_context_houses.png)

*For the new house, the from-scratch picture predicts 19.1, real TabICLv2 predicts 21.2 and default XGBoost predicts 20.0.*

### Attention scaling (QASSMax)

![Attention weight on the matching row and attention entropy against context size](figures/attention_scaling.png)

*Standard softmax fades as the table grows: its weight on the matching row drops from 0.6423 at 10 rows to 0.0015 at 10,000 rows, while log(n) scaling keeps it at 0.9879.*

### Cold start

![Error against number of training rows on California and Adult](figures/cold_start.png)

*With few rows, TabICLv2 starts ahead without tuning: on California with 50 training rows its RMSE is 0.7343, against 0.9812 for tuned XGBoost.*

### Five public tables

![Benchmark of TabICLv2, XGBoost, LightGBM and a linear model on five public tables](figures/benchmark.png)

*TabICLv2 with default settings has the lowest error on breast cancer, wine and California housing; tuned XGBoost is slightly lower on Adult, and the linear model on diabetes.*

### Time and memory scaling

![Time and peak memory against training rows for TabICLv2 and XGBoost](figures/latency_scaling.png)

*At 25,000 training rows, TabICLv2 takes about 22.10 s to fit and predict 1,000 rows, while default XGBoost takes about 0.175 s.*

### Distribution shift

![Predictions beyond the training range and California random versus north/south split](figures/shift_extrapolation.png)

*Beyond the training range both TabICLv2 and XGBoost go flat, and on the north/south California split the linear model has the lowest RMSE (1.48, against 2.00 for TabICLv2 and 2.82 for XGBoost).*

### Messy tables

![Log loss under missing values, rescaled columns and useless columns](figures/robustness.png)

*TabICLv2 keeps the lowest log loss in every condition; with 20 useless columns its log loss is 0.3073, against 0.3972 for default XGBoost.*

## Architecture and SOLID Design

| Module | Responsibility |
|---|---|
| `poc/icl/attention.py` | Softmax, scalable softmax and a toy version of QASSMax |
| `poc/icl/stages.py` | The three TabICLv2 stages: column-wise embedding, row-wise aggregation and in-context attention |
| `poc/icl/tables.py` | The six-house example table |
| `poc/models/base.py` | `Model` interface and the `Trained` result type |
| `poc/models/library.py` | One adapter per library: TabICLv2, XGBoost (default and tuned), LightGBM, linear |
| `poc/models/lightgbm_worker.py` | Trains LightGBM in a separate process to avoid an OpenMP conflict with PyTorch on macOS |
| `poc/experiments/` | `Experiment` base class and one class per experiment; each returns plain data |
| `poc/data.py` | `DataSource` protocol and `PublicData`, which downloads public datasets and checks SHA-256 |
| `poc/results.py` | `ResultReader` / `ResultWriter` protocols and the JSON `ResultStore` |
| `poc/metrics.py` | Evaluation metrics |
| `poc/environment.py` | Device selection (Apple GPU when available) and machine description |
| `poc/figures.py` | Draws charts from saved results only |
| `poc/__main__.py` | Command line that wires the registries, store and figures together |

How the SOLID principles show up:

- **Single responsibility.** Model fitting, result storage and plotting are separate modules; experiments never write files or draw charts.
- **Open/closed.** A new model or experiment is a new class registered in one place (`poc/models/` or `poc/experiments/__init__.py`).
- **Liskov substitution.** Every adapter implements the same `Model` interface, so comparisons treat all models alike.
- **Interface segregation.** `DataSource`, `ResultReader` and `ResultWriter` are small protocols.
- **Dependency inversion.** Experiments receive their data source, so tests can use small in-memory tables.

## Quickstart

```bash
git clone https://github.com/santoshshinde2012/tabicl-lab.git
cd tabicl-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.12 or newer. The first TabICLv2 run downloads the model files from Hugging Face (about 110 MB each). Set `TABICL_DEVICE=cpu` to run TabICLv2 on the CPU instead of the Apple GPU.

```bash
python examples/first_model.py     # TabICLv2 vs. XGBoost on a first dataset
python examples/by_hand.py         # the three TabICLv2 stages on six houses

python -m poc list                 # list the six experiments
python -m poc run qassmax          # run one experiment and save its results
python -m poc run                  # run every experiment
python -m poc figures              # redraw charts from saved results into figures/
python -m poc all                  # run every experiment and redraw every chart
```

`python -m poc run` and `python -m poc figures` accept `--figures DIR` to write charts to another folder. Public datasets are downloaded into `data/` on first use.

## Experiments

| Name | Question |
|---|---|
| `qassmax` | Why attention fades on big tables, and how multiplying by log(n) keeps it sharp. |
| `cold_start` | How well each model learns from a few rows: 50 up to 2,000 training rows. |
| `benchmark` | Head to head on five public tables: three classification, two regression, one of them messy. |
| `scaling` | How time and memory grow with the number of training rows, from 500 to 25,000. |
| `shift` | Where test rows differ from training rows: beyond the training range, and across regions. |
| `robustness` | Messy tables: missing values, features on very different scales, and useless extra columns. |

## Project Structure

```
tabicl-lab/
├── examples/
│   ├── by_hand.py
│   └── first_model.py
├── poc/
│   ├── icl/              # attention, stages, tables
│   ├── models/           # model adapters and LightGBM worker
│   ├── experiments/      # one class per experiment
│   ├── data.py
│   ├── environment.py
│   ├── figures.py
│   ├── metrics.py
│   ├── results.py
│   └── __main__.py       # python -m poc
├── figures/              # measured result charts (PNG)
├── results/              # measured outputs (JSON)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quality and Testing

```bash
ruff check .     # lint
mypy             # type check poc/ and examples/ (targets set in pyproject.toml)
pytest           # unit and integration tests
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Santosh Shinde.
