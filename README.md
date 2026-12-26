# Esik

**Tells you from sensor readings when to replace a machine, holds the share that fails in service near the one you choose, and warns when a machine wears out in a way that your records do not know.**

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Esik/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Esik/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Esik/blob/main/Esik_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Esik/blob/main/Esik_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Esik-demo)
<!-- end -->

**Esik** (from Turkish *eşik*, threshold) decides when to replace a machine that reports readings while it runs, for example an engine or a battery. It learns from past machines of the same kind that were followed until they failed, and it aims at a limit that you choose, such as "at most one machine in ten fails in service".

<p align="center"><img src="results_esik/figures/case.png" width="560" alt="Left: an engine with a known failure mode, the predicted remaining life falls to the threshold and the engine is called in time. Right: an engine with an unknown failure mode, the prediction never falls to the threshold, and only the monitor calls it, long before it fails."></p>

It works in three steps:

1. **A prediction of the remaining life** from the most similar recorded states of the past machines. Any predictor of your own does as well.
2. **A calibrated threshold** (conformal calibration). The machine is replaced when the prediction falls to the threshold for the first time. The threshold comes from the past machines. An error that shifts all predictions alike, or at least leaves them in the same order, costs nothing. An error that differs from machine to machine costs unused life, and `replay` tells from the past machines how much on average, before the rule is used. No model of the wear is assumed.
3. **A monitor for failure modes that nobody has recorded.** Such an engine looks young, so its prediction may never fall to the threshold. The monitor calls machines that move away from everything that the past ones have shown. What has to follow its call is for you to choose. With `limits="joint"`, the setting of our experiments, both limits come from one calibration, and a machine that the monitor calls has to be taken out: the threshold no longer protects it. With `limits="separate"` an inspection is enough. The threshold then holds for every machine, also for one that was looked at and sent back (`by_threshold` of the decision).

**Older work.** Choosing a predictor by the breakdowns and the lost life that it would have caused on past cycles is an older idea: G. A. Susto and others described it in 2015 ([doi 10.1109/TII.2014.2349359](https://doi.org/10.1109/TII.2014.2349359)). Esik adds the limit on failures, the lead time, and a check of how close the forecast comes.

**What is guaranteed.** The share of failures stays at or below the level, on average over machines that could as well have been among the past ones, if the predictor has not seen the past machines: give such predictions to `calibrate`. `Replacement` uses every past machine twice, to predict and to calibrate, because halving few records costs life. That form has no guarantee, and our main tests ran in it. There it stayed at the level asked for with engines and battery cells (9.6 percent of the engines failed at 10), but not with the solar batteries (26 percent at 20).

## Installation and quick start

```bash
# Python 3.10 or newer, numpy, and g++: the search is compiled at the first use
pip install git+https://github.com/ilkimaydar/Esik
python -m esik.selftest  # about ten seconds of processor time
```

```python
from esik import Replacement, workshop

# 60 invented machines that failed: one row per cycle, one column per reading
past = workshop(60, seed=1)
# the workshop needs 30 cycles; at most one machine in ten may fail in service
rule = Replacement(past, lead=30, level=0.10)
seen = rule.expected
print(f"threshold {rule.threshold:.1f} cycles; on the past machines {seen['fails']:.0%} fail "
      f"and {seen['unused']:.1f} cycles stay unused")

# a machine in service
new = workshop(1, seed=7)[0]
print("after 100 cycles:", rule.follow(new[:100]).reason or "keep it running")
# its whole life, to see how the rule does
d = rule.follow(new)
print(f"replaced at cycle {d.cycle} by the {d.reason}; it fails at cycle {len(new)}")

# a failure mode that no past machine had
odd = workshop(1, seed=8, mode="unknown")[0]
d = rule.follow(odd)
print(f"called at cycle {d.cycle} by the {d.reason}; it fails at cycle {len(odd)}")
```

prints

```text
threshold 49.5 cycles; on the past machines 10% fail and 20.0 cycles stay unused
after 100 cycles: keep it running
replaced at cycle 144 by the threshold; it fails at cycle 210
called at cycle 82 by the monitor; it fails at cycle 136
```

### With a predictor of your own

`calibrate` and `replay` need only the predictions for past machines that the predictor has not seen, cycle by cycle, and the lives of these machines.

```python
import numpy as np
from esik import calibrate, replay

rng, lead = np.random.default_rng(0), 30
lives = rng.integers(130, 360, 200)
true = [np.minimum(125, t - np.arange(1, t + 1)) for t in lives]
# every prediction 20 cycles too high
shared = [p + 20 for p in true]
# an error of its own for every machine
apart = [p + rng.normal(0, 10) for p in true]
for name, paths in (("shared error of 20 cycles", shared),
                    ("error that differs, 10 cycles", apart)):
    r = replay(paths, lives, lead, 0.10)
    threshold = calibrate(paths, lives, lead, 0.10)
    print(f"{name}: threshold {threshold:.0f}, unused life {r['unused']:.1f} cycles")
```

prints

```text
shared error of 20 cycles: threshold 50, unused life 0.0 cycles
error that differs, 10 cycles: threshold 42, unused life 14.7 cycles
```

## What we measured

**Engines with a recorded failure mode** (C-MAPSS, simulated turbofan engines). The workshop needs 30 cycles, and one engine in ten may fail in service. Each rule uses its own predictor and the same calibration:

| predictor | fail in service | unused cycles |
|---|---|---|
| nearest states (Esik) | 9.6 % | 8.3 |
| small neural networks | 8.3 % | 8.0 |
| boosted trees | 8.0 % | 9.5 |
| average of similar machines | 10.5 % | 17.0 |
| none: replacement at a fixed age | 9.4 % | 75.7 |

All stay near the ten percent that were asked for; what a predictor buys is less unused life, and ours is about as good as the best.

**349 engines whose failure mode the records lack:**

| rule | fail in service (95 percent interval) |
|---|---|
| threshold alone | 97 % (95 to 99) |
| threshold or an age limit | 31 % (26 to 36) |
| the same with each of the two at a promised 5 percent | 21 % (17 to 26) |
| threshold with a residual chart | 4.5 % (3.1 to 6.0) |
| threshold with the Mahalanobis distance | 2.4 % (1.3 to 3.6) |
| **threshold with our monitor** | 0 % (0 to 1.1) |

Known monitors come close; the step that matters is to have one at all. All engines that the age limit loses have the same failure mode, one of the two in these data, which shortens their life. Longer notice is harder: with 60 cycles in place of 30, ours missed 4 percent of these engines. All tables: [`results_esik/tables/tables.md`](results_esik/tables/tables.md).

## Where it does not help

* **The monitor does not say how long a machine will last.** It only says that the machine is unlike the records. The simulated engines with an unrecorded failure mode are called after about 48 percent of their life, so replacing all of them at once would waste the other half.
* **An age limit beside the threshold is a simpler second signal, and it can come too late.** On a second set of simulated engines (N-CMAPSS) this rule loses 0 percent of the engines whose failing component the records lack and the monitor 3, so the age limit is the better choice there. On the older simulator (C-MAPSS) it came too late for about half of the engines with a new failure mode that shortens life. That is one failure mode of one simulator, so the evidence is thin, and whether new modes shorten the life of real machines is open. Its price is higher: where the failure mode is a recorded one, its unused life is three times that of the monitor, or more. Which of the two signals fits cannot be read from the records. If a failure costs 4 replacements or more, the monitor is the smaller risk: at ten, taking it wrongly cost about a quarter of what the age limit cost where that was the wrong one.
* **The guarantee is an average, and it ends at the border of the fleet.** For another type or another way of use nothing is promised.
* **Few past machines.** One in ten needs at least 9 past machines, one in a hundred 99. The smallest number that a level allows is too small in practice: with ten solar batteries to calibrate, 26 percent failed at a promised 20. Keeping half of the machines for the threshold alone cost 2 to 3 cycles of life on three of our engine sets, and 14 on the one with 25 engines per half and two failure modes.
* **Fleets that are still young.** While most machines are still running, the safe form of the rule replaces nearly everything too early. The form with an observation limit repairs a part of this: no machine then stays in service beyond the age to which past machines were followed.
* **Other predictors can be better.** On battery cells boosted trees leave 29 cycles unused and this package's prediction 61. `replay` shows such a difference beforehand.
* Four of the six main sets are simulated engines, and the cells were measured in a laboratory.

## Notebooks for Google Colab

[`Esik_Quickstart.ipynb`](Esik_Quickstart.ipynb) plays the rule on invented machines in half a minute. [`Esik_Benchmarks.ipynb`](Esik_Benchmarks.ipynb) repeats our measurements: it fetches the C-MAPSS engines from NASA, repeats the running example and the comparison on one set of engines, and counts the main numbers again from the stored rows, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Reproducing the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| running example (100 past and 100 new engines) | the same | under a minute |
| all runs | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12, Intel(R) Xeon(R) CPU @ 2.20GHz), 51 GB of memory, Python 3.13 | 4.9 hours together |

No graphics processor was used.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Esik && cd Esik
pip install ".[dev]"                 # most of the clone is raw results
# the statements behind the method on random and hostile tables
python verify_esik_theory.py
# modules, unit tests, recount of the printed numbers, tables, figures
python verify_esik_harness.py
```

### 2. The runs

[`results_esik/runs.md`](results_esik/runs.md) is the table of the 23 runs with their commands and minutes, 4.9 hours together. `python run_esik_benchmarks.py --run NAME` starts one inside [`study/`](study), the complete archive of the experiments.

### 3. Tables and figures from the stored results

```bash
python export_esik_tables.py       # results_esik/tables/tables.md
python plot_esik_figures.py        # results_esik/figures/*.pdf and *.png
```

## Results in this repository

* [`results_esik/tables/`](results_esik/tables): the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* [`results_esik/figures/`](results_esik/figures): our figures.
* [`study/results/runs/`](study/results/runs): what every run wrote, one row per rule and machine (not only means); [`study/results/paper/printed_numbers.csv`](study/results/paper/printed_numbers.csv) names the file behind each number of the text.

## Structure

* [`esik/`](esik): the package. `replacement.py` (the rule as a user runs it), `selftest.py`, and three files of the experiments: `rul.py` (condition factors, states, predictors, monitors, calibration), `plane.py` with `engine/plane.cpp` (search for the nearest states).
* [`study/`](study): programs, plans, tests and results of the experiments; start with [`study/README.md`](study/README.md) and [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) (addresses, versions, checksums and licences of all public data).
* [`project.json`](project.json) with name, author, version and addresses; [`sync_metadata.py`](sync_metadata.py) writes them into all other files.
* [`verify_esik_theory.py`](verify_esik_theory.py), [`verify_esik_harness.py`](verify_esik_harness.py), [`run_esik_benchmarks.py`](run_esik_benchmarks.py), [`export_esik_tables.py`](export_esik_tables.py), [`plot_esik_figures.py`](plot_esik_figures.py), [`figures/`](figures), [`tests/`](tests) (threshold, promise and replay against plain loops, on predictions that hypothesis draws, `python -m pytest tests`).

## Questions and faults

Open an issue at https://github.com/ilkimaydar/Esik/issues with the command, its whole output and the versions of Python, numpy and g++, or write to ilkim.aydar@udc.edu.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026esik,
  author = {Aydar, Ilkim},
  title = {Esik: tells from sensor readings when to replace a machine, with a share of failures that you choose and a watch for unknown kinds of failure (predictive maintenance)},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Esik},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md), except [`study/results/runs/S4c/bboxx_calls.npz`](study/results/runs/S4c/bboxx_calls.npz), which is CC BY-NC 4.0 like its source ([`THIRD_PARTY.md`](THIRD_PARTY.md)). No data of others are contained; the programs fetch them from the addresses in [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) and stop if a file is missing or its checksum differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
