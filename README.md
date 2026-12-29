# Deep Galerkin Method for a stochastic multi-site fishery

Code and numerical data of the article

> M. A. M. T. Baldé, S. Ly, L. Tendeng, *A Deep Galerkin Method for the Hamilton–Jacobi–Bellman Equation Arising in
> Stochastic Multi-Site Fisheries Management*.

It solves the HJB equation of the article for L = 2, 9 and 99 fish aggregating devices (state dimension 3, 10 and 100),
compares the result with a finite-difference solution for L = 2, and evaluates the learned policies by Monte Carlo.

## Installation

Python 3.10 or later and `gcc`. The CPU version of PyTorch is enough.

    pip install -r requirements.txt

## Running the experiments

    python run.py --config quick     # short budgets, to check the installation
    python run.py                    # the budgets of the article
    python run.py --list             # plan and state of the tasks
    python run.py --only 'L2'        # only the tasks whose name matches
    python run.py --cores 16         # number of cores

A run can be interrupted and started again with the same command: finished tasks are skipped and trainings resume from
their last checkpoint. The outputs go to `results_full/` (or `results_quick/`): `figures/`, `tables/`, `summary.json`, `logs/`.

The full budgets need several hours for each large network (2.3 h for L = 9 and 6.9 h for L = 99 with the L²-loss on the
machine of the article) and a few gigabytes of disk for the finite-difference solutions.

## Files

| file | content |
|---|---|
| `run.py` | list of all the runs, with their parameters and seeds, and scheduler |
| `src/model.py` | model, truncated domain, data of the three instances |
| `src/fd3.c`, `src/fdref.py` | finite-difference reference, L = 2 |
| `src/dgm.py` | network, residual, natural gradient and Adam, sampling, losses |
| `src/mc.py` | Monte Carlo evaluation of the policies |
| `src/post.py` | sections, residuals, errors and bounds |
| `src/constants.py` | constants of the analysis |
| `src/paths.py` | residual along the controlled paths (additional check, not used in the article) |
| `src/figures.py` | figures and tables |
| `paper_results/` | numerical data and figures of the article |

In `paper_results/post/`, `L2_g0.json` is the original problem (no penalization) and `L2_nocut.json` compares the network
of `L2_mu.json` with the finite-difference solution of the model without cut-off. These two files were computed on
another machine than the others, with the same settings.

Units: biomass in units of 5 tonnes in the computations and in tonnes in the figures, money in thousands of dollars,
time in years.
