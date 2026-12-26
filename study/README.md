# The experiments behind Esik: programs, data sources, results

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation. Contact: ilkim.aydar@udc.edu

**What we asked.** A machine is replaced as soon as its predicted remaining life falls below a threshold. Past machines set this threshold, so that no more than the agreed part of the new ones breaks down before it is replaced. We ask what a prediction error costs in unused life under such a rule, what happens to machines with a failure mode that no past machine had, and how a monitor for unknown modes, calibrated together with the threshold, brings the promise back. Predictors are planes through nearest states, means, votes of whole machines, boosted trees and small networks.

## Start here
The notebook `Esik_Benchmarks.ipynb` at the top of the repository repeats the main measurements and says PASS or FAIL for each number.

## Folders
| folder | content |
|---|---|
| `src/rule/` | `rul.py` (condition factors, states, planes, votes, monitors, calibration), `plane.cpp` with `plane.py` (search for the nearest states), `rules.py` (the rule on one split), `tasks.py` (settings chosen on past machines, trees), `edge.py` (labels of the failure modes), `data.py` and `loaders.py` (public data with checksums), `run.py` (the study) |
| `src/closed_test/` | `sealed.py`: the tests on N-CMAPSS and on batteries of solar home systems, two sets that nobody had opened before the rule and all criteria were fixed (`plans/PLAN_SEALED.md` with its additions), with the versions of `data.py` and `loaders.py` of that day |
| `src/networks/` | `s5.py`: the small networks on the same splits |
| `src/nets/` | nine trained models under a plan of their own (`plans/PLAN_NETS.md`): ridge regression, boosted trees and seven networks, written in a separate session; `same_halves/` runs our predictors on the same halves |
| `src/second_program/` | the running case counted once more by a program that shares no code with the first |
| `src/public_predictions/` | `yy_late.py`: late and never in the public predictions of another group |
| `src/case/` | the running example: one engine with a known and one with an unknown failure mode |
| `src/tables/` | `final.py` and `deliver.py` turn the rows of the runs into tables and figure series with intervals, `judge.py` gives the verdict on every hypothesis of the plans, `two_checks.py`, `further_numbers.py`, `further_numbers_2.py`, `further_numbers_3.py`, `further_numbers_4.py`, `further_numbers_5.py`, `further_numbers_6.py` and `uncut_lives.py` compute further values: separate halves, records that ended early, lives that are not cut (`second_count.py` and `second_count_2.py` count the newest of them once more), `paper_tables.py` runs the programs of `text/`, which wrote every table and every derived number in `results/paper/`, and compares, `recount.py` counts the main numbers again with code of its own |
| `src/fetch_public.py` | fetches the C-MAPSS engines and compares the checksums |
| `results/` | `runs/`: what every run wrote (rows per machine, summaries); `runs_short/`: the few rows of them that the notebook needs; `final/`: numbers with intervals and figure series; `case/`: the running example; `paper/`: the numbers behind every table, `printed_numbers.csv` lists every number of the text with its file; `figures/`; `nets/`: accuracy, decisions and stored predictions of the nine trained models; `published/`: errors that others published, with their source |
| `plans/` | hypotheses, limits and programs that were fixed before the runs, with all additions |
| `tests/` | unit tests, a test that repeats known results, and four programs that check the engine and the statements of our experiments numerically |

`MANIFEST.tsv` lists every file with size and SHA-256. `PROVENANCE.tsv` gives for every program the SHA-256 of the file that ran, and says whether anything besides comments was changed for this archive.

## Which file, which program
| numbers in | made by |
|---|---|
| `results/figures/case.data.csv` | `src/case/case.py` |
| `results/paper/table_related.csv` | reading of the literature |
| `results/figures/method.data.csv` | `src/case/neighbours.py`, `drift.py`, `window30.py`, `early.py` |
| `results/figures/errors.data.csv` | computed example and `src/case/case.py` |
| `results/paper/table_data.csv` | `src/rule/data.py` (counts of the runs) |
| `results/final/fig_main.csv` | `src/rule/run.py`, `src/tables/final.py`, `deliver.py` |
| `results/paper/table_rule.csv` | `src/rule/run.py`, `src/networks/s5.py`, `src/tables/final.py` |
| `results/final/fig_price_a.csv` | `src/rule/run.py`, `src/tables/final.py`, `deliver.py` |
| `results/paper/table_remedies.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py` |
| `results/final/fig_mode_a.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py`, `deliver.py` |
| `results/paper/table_check.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py` |
| `results/paper/table_running.csv` | `src/rule/run.py` (running), `src/tables/final.py`, `deliver.py` |
| `results/paper/table_forms.csv` | `src/rule/run.py`, `src/tables/final.py` |
| `results/paper/table_sealed.csv` | `src/closed_test/sealed.py`, `src/tables/sealed_read.py` |
| `results/paper/table_accuracy.csv` | `src/rule/run.py` (official test), `src/networks/s5.py`; published values from the cited works |
| `results/paper/tableS_accuracy.csv` | `src/rule/run.py` (official test), `src/networks/s5.py` |
| `results/paper/tableS_challenge.csv` | `src/rule/run.py` (official test), `src/networks/s5.py` |
| `results/final/fig_late.csv` | `src/rule/run.py`, `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_engines.csv` | `src/rule/run.py`, `src/networks/s5.py`, `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_cells.csv` | `src/rule/run.py` (cells), `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_trained.csv` | `src/nets/` (nine trained models), `src/nets/same_halves/` (our predictors on the same halves), `src/tables/text/derive_more_3.py` |
| `results/paper/tableS_unknown.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_monitors.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_first.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_rare.csv` | `src/rule/run.py` (unknown mode), `src/tables/final.py`, `deliver.py` |
| `results/paper/tableS_running.csv` | `src/rule/run.py` (running), `src/tables/final.py`, `deliver.py` |
| `results/final/verdicts_short.json` | `src/tables/judge.py` |
| `results/final/sealed_ncmapss.json` | `src/tables/sealed_read.py` |
| `results/paper/tableS_files.csv` | the same |
| `results/paper/tableS_sealed.csv` | the same |
| `results/final/table_sealed_bboxx.csv` | `src/closed_test/sealed.py`, `src/tables/sealed_read.py` |
| `results/paper/tableS_runs.csv` | `src/tables/final.py`, `deliver.py`; minutes from the runs |

## Runs, machine and time
Machine of all runs: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12, Intel(R) Xeon(R) CPU @ 2.20GHz), 51 GB of memory, Python 3.13. Minutes from the first to the last cell of a run. "Beside other jobs" means that other programs ran on the same machine, so these times are upper values.

| run | what | command | minutes | machine shared | result |
|---|---|---|---|---|---|
| 23c | engines: the rule with every predictor, 30 divisions of the engines | `cd src/rule; RUL_ONLY=used RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 33` | 16.6 | beside other jobs | `results/runs/`, S1 |
| 22d | engines and cells: errors near the threshold and at the last cycle; official test with several cuts of the lives | `cd src/rule; RUL_ONLY=edge,official python3 run.py --jobs 8 --minutes 36` | 4.8 | beside other jobs | `results/runs/`, 22d and S1 |
| 25c | engines with an unknown failure mode | `cd src/rule; RUL_ONLY=newmode python3 run.py --jobs 8 --minutes 36` | 12.5 | beside other jobs | `results/runs/`, S2 |
| 25d | first failures and rare modes | `cd src/rule; RUL_ONLY=firsts python3 run.py --jobs 8 --minutes 36` | 30.9 | beside other jobs | `results/runs/`, S2 |
| 24b | engines and cells that are still running | `cd src/rule; RUL_ONLY=running python3 run.py --jobs 8 --minutes 33` | 23.8 | beside other jobs | `results/runs/`, S3b, S10 and 24b |
| 23d | battery cells: the rule on lives that are not cut, 30 divisions | `cd src/rule; RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 33` | 12.9 | beside other jobs | `results/runs/`, 23d |
| 22c | battery cells: accuracy over the whole life | `cd src/rule; RUL_ONLY=cells python3 run.py --jobs 8 --minutes 36` | 12.1 | beside other jobs | `results/runs/`, 22c |
| S1 | engines, the first 16 divisions, with the predictor that the replay chooses; read before 23c | `cd src/rule; RUL_SHORT=1 RUL_ONLY=used,official RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 20` | 16.0 | beside other jobs | `results/runs/`, S1 |
| S2 | the first divisions of 25c and 25d, read before them; replaced by them | `cd src/rule; RUL_SHORT=1 RUL_ONLY=newmode,firsts RUL_SETS=FD001,FD002,FD003,FD004,MATR python3 run.py --jobs 8 --minutes 22` | 24.6 | beside other jobs | `results/runs/`, S2 |
| S3a | battery cells: the rule with every predictor; machines still running | `cd src/rule; RUL_SHORT=1 RUL_ONLY=used,running RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18` | 12.4 | beside other jobs | `results/runs/`, S3a |
| S3b | the first divisions of 24b for the engines, read before it; replaced by it | `cd src/rule; RUL_SHORT=1 RUL_ONLY=running RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 12` | 4.2 | alone | `results/runs/`, S3b |
| S3c | battery cells, lives cut at 0.6 of the median life | `cd src/rule; RUL_SHORT=1 RUL_CUT=0.6 RUL_SLOW=1 RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18` | 9.9 | alone | `results/runs/`, S3c |
| S5a | small networks: official test and rule on the engines | `cd src/networks; python3 -B s5.py main --jobs 8 --minutes 22` | 9.0 | alone | `results/runs/`, S5a |
| S5b | small networks: engines with an unknown failure mode | `cd src/networks; python3 -B s5.py unknown --jobs 8 --minutes 22` | 20.5 | beside other jobs | `results/runs/`, S5b |
| S4a | N-CMAPSS, the set that stayed closed until everything was fixed | `cd src/closed_test; mkdir -p big out; python3 fetch.py https://filedn.eu/loXpIrTnEJNpqcMnQVXex9m/PhmDatasets/NCMAPSS.zip big/NCMAPSS.zip 14731292999 ce971aede97e824c6531c5e41e1db897 12; python3 sealed.py ncmapss --jobs 8 --splits 50` | 7.7 | alone | `results/runs/`, S4a |
| S4c | batteries of solar home systems, the second set that stayed closed | `cd src/closed_test; mkdir -p out && python3 sealed.py bboxx --jobs 8 --splits 50 --minutes 25` | 28.2 | alone | `results/runs/`, S4c |
| S9a | engines: the replay in every single division | `cd src/rule; RUL_SHORT=1 RUL_BARE=1 RUL_ONLY=used RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 18` | 7.1 | beside other jobs | `results/runs/`, S9a |
| S9b | battery cells: the replay in every single division | `cd src/rule; RUL_SHORT=1 RUL_BARE=1 RUL_CUT=0.6 RUL_SLOW=1 RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18` | 7.5 | beside other jobs | `results/runs/`, S9b |
| S10 | two further checks: separate halves with the chosen monitor; records that ended early, counted as another group defines them | `cd src/rule; RUL_SHORT=1 RUL_HALVES=1 RUL_ONLY=used,newmode,running RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 15` | 9.0 | beside other jobs | `results/runs/`, S10 |
| S11 | engines with an unrecorded failure mode, with and without the usual cut of the remaining lives at 125 cycles | `cd src/rule; bash both.sh 8` | 4.4 | beside other jobs | `results/runs/`, S11 |
| S12 | our predictors on the halves of the nine trained models of `src/nets/` | `cd src/nets/same_halves; bash run.sh 8` | 3.6 | beside other jobs | `results/runs/`, S12 |
| 51 | the running case counted once more by a second program, with other settings | `cd src/second_program; python3 fetch.py; LOADERS=. CMAPSS=cm python3 run_job.py case --jobs 4 --minutes 36` | 14.6 | beside other jobs | `results/runs/`, 51 |
| S6 | late and never in the public predictions of another group | `cd src/public_predictions; python3 -B yy_late.py --minutes 24` | 2.2 | beside other jobs | `results/runs/`, S6 |

The finished runs took 294 minutes together. The running example takes about 11 processor seconds.

## Data
All data sets are public. Addresses, versions, licences and what may be passed on stand in `DATA_SOURCES.md`. No raw data lie in this archive; the programs fetch what they need and compare checksums.

## Repeat the small run (a few minutes)
Needs Linux with g++.
```
pip install -r requirements.txt                                              # exact versions of the runs, Python 3.11 or newer; else: pip install numpy scipy pandas requests scikit-learn pytest hypothesis
python3 -m pytest -q tests                                                   # builds src/rule/libplane.so first
python3 src/fetch_public.py                                                  # C-MAPSS, 12 MB
mkdir -p src/case/results && python3 src/case/case.py                        # the running example, result in src/case/results
cd src/rule && RUL_SHORT=1 RUL_ONLY=used,official RUL_SETS=FD001 python3 run.py --jobs 2 --minutes 10     # the rule on one set, result in src/rule/out
cd ../.. && python3 src/tables/recount.py                                    # main numbers, PASS or FAIL
python3 src/tables/paper_tables.py                                           # every table again from the stored results, half a minute
python3 tests/check_statements.py                                            # the statements of our experiments on random cases, half a minute
```

## Repeat the full run
All libraries: `pip install -r requirements_full.txt`. The commands stand in the table above, one after the other; every run writes into the folder `out` beside its program (the networks into `src/rule/out`), so move the folder away before the next run. The battery cells need 2 GB of disk. Then
```
cd results/runs; T=../../src/tables                                           # the folders hold the results of the runs, see README.md there
python3 $T/judge.py - S1 S1,S3c 24b,S10 S2 --b 4000 --save verdicts.json
python3 $T/final.py S1 S1 S1,S3c 24b,S10 S2 final.json --b 4000 && python3 $T/deliver.py final.json tables --monitor "scaled own start"
python3 $T/by_division.py S9a S9b ../final/first_runs/final.json replay_by_division.json
python3 $T/two_checks.py short/S10 two_checks.json
for f in further_numbers further_numbers_2 further_numbers_3 further_numbers_4 further_numbers_5 further_numbers_6 uncut_lives; do python3 $T/$f.py FOLDER; done; python3 $T/second_count.py; python3 $T/second_count_2.py
```

## Limits
- Four of the six sets are simulated engines. The cells were measured in a laboratory.
- Runs 22c, 22d, 23c, 23d, 24b, 25c, 25d, S2, S3a and S3b used the version of `data.py`, `rules.py` and `run.py` before some additions (a predictor chosen by the replay on past machines, lives of cells cut at a share of the median life, rows that a review asked for). The rows of all other rules come from the same lines of code; `CHANGELOG.md` gives the checksums of these three files.
- Splits and resamples are drawn with fixed seeds. The search engine is compiled for the processor at hand, so the last digits of a prediction can differ between machines; the notebook compares with small tolerances.

## Licence
Programs: MIT. Texts, plans and results: CC BY 4.0. See the front page of the repository; the data keep the licences of their owners.

## How this archive was made
Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
