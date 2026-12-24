# Esik

**Decides from its readings when a machine has to be replaced, keeps the share of failures that you allow, and notices a kind of failure that nobody has recorded.**

Kept by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Esik/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Esik/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Esik/blob/main/Esik_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Esik/blob/main/Esik_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Esik-demo)
<!-- end -->

**Esik** (from Turkish *eşik*, threshold) decides when to replace a machine that reports readings while it runs, for example an engine or a battery. It learns from past machines of the same kind that were followed until they failed, and it keeps a promise such as "at most one machine in ten fails in service". It works in three steps:

1. **A prediction of the remaining life** from the most similar recorded states of the past machines. Any predictor of your own does as well.
2. **A threshold with a promise.** The machine is replaced when the prediction falls to the threshold for the first time. The threshold comes from the past machines, so an error that all machines share costs nothing. An error that differs from machine to machine costs unused life, and `replay` tells from the past machines how much, before the rule is used.
3. **A monitor for failure modes that nobody has recorded.** Of 349 simulated engines whose failure mode is missing in the records, 97 percent fail in service under the threshold alone, and 80 percent are never called at all. The monitor calls all of them in time. Threshold and monitor are calibrated together, so one promise covers both.

## Installation and quick start

```bash
pip install git+https://github.com/ilkimaydar/Esik      # Python 3.10 or newer, needs numpy; the search for similar states is compiled at the first use (g++)
python -m esik.selftest  # a few seconds
```

```python
from esik import Replacement, workshop

past = workshop(60, seed=1)                                 # 60 invented machines that failed: one row per cycle, one column per reading
rule = Replacement(past, lead=30, level=0.10)               # the workshop needs 30 cycles; at most one machine in ten may fail in service
print(f"threshold {rule.threshold:.1f} cycles; on the past machines {rule.expected['fails']:.0%} fail and {rule.expected['unused']:.1f} cycles stay unused")

new = workshop(1, seed=7)[0]                                # a machine in service
print("after 100 cycles:", rule.follow(new[:100]).reason or "keep it running")
d = rule.follow(new)                                        # its whole life, to see how the rule does
print(f"replaced at cycle {d.cycle} by the {d.reason}; it fails at cycle {len(new)}")

odd = workshop(1, seed=8, mode="unknown")[0]                # a failure mode that no past machine had
d = rule.follow(odd)
print(f"called at cycle {d.cycle} by the {d.reason}; it fails at cycle {len(odd)}")
```

### With a predictor of your own

`calibrate` and `replay` need only the predictions for past machines that the predictor has not seen, cycle by cycle, and the lives of these machines.

```python
import numpy as np
from esik import calibrate, replay

rng, lead = np.random.default_rng(0), 30
lives = rng.integers(130, 360, 200)
true = [np.minimum(125, t - np.arange(1, t + 1)) for t in lives]
shared = [p + 20 for p in true]                                      # every prediction 20 cycles too high
apart = [p + rng.normal(0, 10) for p in true]                        # an error of its own for every machine
for name, paths in (("shared error of 20 cycles", shared), ("error that differs, 10 cycles", apart)):
    r = replay(paths, lives, lead, 0.10)
    print(f"{name}: threshold {calibrate(paths, lives, lead, 0.10):.0f}, unused life {r['unused']:.1f} cycles")
```

## Notebooks for Google Colab

`Esik_Quickstart.ipynb` plays the rule on invented machines in half a minute. `Esik_Benchmarks.ipynb` repeats our measurements: it fetches the C-MAPSS engines from NASA, repeats the running example and the comparison on one set of engines, and counts the main numbers again from the stored rows, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Reproducing the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| running example (100 past and 100 new engines) | the same | under a minute |
| all runs | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 2.7 hours together |

No graphics processor was used.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Esik && cd Esik
pip install ".[dev]"
python verify_esik_theory.py       # the statements behind the method on random and hostile tables
python verify_esik_harness.py      # modules, unit tests, recount of the printed numbers, tables, figures
```

### 2. The runs

`python run_esik_benchmarks.py --list` names every run with its command, `--run NAME` starts one inside `study/`, the complete archive of the experiments.

| run | what | minutes |
|---|---|---|
| S1 | engines: the rule with every predictor; official test | 16.0 |
| S2 | engines with an unknown failure mode; first failures; rare modes | 24.6 |
| S3a | battery cells: the rule with every predictor; machines still running | 12.4 |
| S3b | engines that are still running | 4.2 |
| S3c | battery cells, lives cut at 0.6 of the median life | 9.9 |
| S5a | small networks: official test and rule on the engines | 9.0 |
| S5b | small networks: engines with an unknown failure mode | 20.5 |
| S4a | N-CMAPSS, the set that stayed closed until everything was fixed | 7.7 |
| S4c | batteries of solar home systems, the second set that stayed closed | 28.2 |
| S9a | engines: the replay in every single division | 7.1 |
| S9b | battery cells: the replay in every single division | 7.5 |
| S10 | two further checks: separate halves with the chosen monitor; records that ended early, counted as another group defines them | 9.0 |
| S11 | engines with an unrecorded failure mode, with and without the usual cut of the remaining lives at 125 cycles | 4.4 |
| S6 | late and never in the public predictions of another group | 2.2 |

### 3. Tables and figures from the stored results

```bash
python export_esik_tables.py       # results_esik/tables/tables.md
python plot_esik_figures.py        # results_esik/figures/*.pdf and *.png
```

## Results in this repository

* `results_esik/tables/`: the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* `results_esik/figures/`: our figures.
* `study/results/runs/`: what every run wrote, one row per rule and machine (not only means); `study/results/paper/printed_numbers.csv` names the file behind each number of the text.

## Structure

* `esik/`: the package. `replacement.py` (the rule as a user runs it), `selftest.py`, and three files of the experiments: `rul.py` (condition factors, states, predictors, monitors, calibration), `plane.py` with `engine/plane.cpp` (search for the nearest states).
* `study/`: programs, plans, tests and results of the experiments; start with `study/README.md` and `study/DATA_SOURCES.md` (addresses, versions, checksums and licences of all public data).
* `project.json` with name, author, version and addresses; `sync_metadata.py` writes them into all other files.
* `verify_esik_theory.py`, `verify_esik_harness.py`, `run_esik_benchmarks.py`, `export_esik_tables.py`, `plot_esik_figures.py`, `figures/`.

## Where it does not help

* **The monitor does not say how long a machine will last.** It asks for an inspection. The simulated engines with an unrecorded failure mode are called after about 48 percent of their life, so replacing all of them at once would waste the other half.
* **A fixed age can protect as well.** Of the 349 engines, those whose new failure mode takes longer than the recorded one are saved by replacement at a fixed age, too, and it leaves 144 cycles unused, about as many as the monitor. Where the new mode is the faster one, the fixed age loses half of the engines and more, and the monitor loses none.
* **An age limit beside the threshold is a simpler second signal.** Replaced at the threshold or at the age limit, whichever comes first, 31 percent of the engines with an unrecorded mode still fail. On N-CMAPSS this rule loses 0 percent and the monitor 3, so the age limit is the better choice there. Its price is higher: where the failure mode is a recorded one, its unused life is three times that of the monitor, or more.
* **The usual cut of the remaining lives does not explain the failures.** Trained and used without the cut at 125 cycles, the threshold alone still loses 96 percent of the engines with an unrecorded mode.
* **A missing component is not always an unknown symptom.** On the second set of simulated engines, N-CMAPSS, 35 percent of the engines whose failing component is missing in the records fail under the threshold alone, not nearly all, and the monitor calls 20 of the 74 engines before their fault begins.
* **The promise is an average, and it ends at the border of the fleet.** It holds for new machines that could as well have been among the past ones. For another type or another way of use nothing is promised.
* **Few past machines.** One in ten needs at least 9 past machines, one in a hundred 99. The smallest number that a level allows is too small in practice: with ten solar batteries to calibrate, 26 percent failed at a promised 20.
* **Fleets that are still young.** While most machines are still running, the safe form of the rule replaces nearly everything too early. The form with an age limit repairs a part of this.
* **Other predictors can be better.** On the battery cells boosted trees leave 29 cycles unused and this package's prediction 61. `replay` shows such a difference beforehand.
* Four of the six main sets are simulated engines, and the cells were measured in a laboratory.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026esik,
  author = {Aydar, Ilkim},
  title = {Esik: when to replace a machine, with a share of failures that you choose and a watch for unknown kinds of failure},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Esik},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md), with one exception that `THIRD_PARTY.md` names. No data of others are contained; the programs fetch them from the addresses in `study/DATA_SOURCES.md` and stop if a file is missing or its checksum differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
