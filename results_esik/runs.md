# Our runs
`python3 run_esik_benchmarks.py --run NAME` starts one of them inside [`study/`](../study); `--dry` only prints its command. The minutes are those of our machine: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12, Intel(R) Xeon(R) CPU @ 2.20GHz), 51 GB of memory, Python 3.13.

| name | what | minutes | command |
|---|---|---|---|
| 23c | engines: the rule with every predictor, 30 divisions of the engines | 16.6 | `` cd src/rule; RUL_ONLY=used RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 33 `` |
| 22d | engines and cells: errors near the threshold and at the last cycle; official test with several cuts of the lives | 4.8 | `` cd src/rule; RUL_ONLY=edge,official python3 run.py --jobs 8 --minutes 36 `` |
| 25c | engines with an unknown failure mode | 12.5 | `` cd src/rule; RUL_ONLY=newmode python3 run.py --jobs 8 --minutes 36 `` |
| 25d | first failures and rare modes | 30.9 | `` cd src/rule; RUL_ONLY=firsts python3 run.py --jobs 8 --minutes 36 `` |
| 24b | engines and cells that are still running | 23.8 | `` cd src/rule; RUL_ONLY=running python3 run.py --jobs 8 --minutes 33 `` |
| 23d | battery cells: the rule on lives that are not cut, 30 divisions | 12.9 | `` cd src/rule; RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 33 `` |
| 22c | battery cells: accuracy over the whole life | 12.1 | `` cd src/rule; RUL_ONLY=cells python3 run.py --jobs 8 --minutes 36 `` |
| S1 | engines, the first 16 divisions, with the predictor that the replay chooses; read before 23c | 16.0 | `` cd src/rule; RUL_SHORT=1 RUL_ONLY=used,official RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 20 `` |
| S2 | the first divisions of 25c and 25d, read before them; replaced by them | 24.6 | `` cd src/rule; RUL_SHORT=1 RUL_ONLY=newmode,firsts RUL_SETS=FD001,FD002,FD003,FD004,MATR python3 run.py --jobs 8 --minutes 22 `` |
| S3a | battery cells: the rule with every predictor; machines still running | 12.4 | `` cd src/rule; RUL_SHORT=1 RUL_ONLY=used,running RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18 `` |
| S3b | the first divisions of 24b for the engines, read before it; replaced by it | 4.2 | `` cd src/rule; RUL_SHORT=1 RUL_ONLY=running RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 12 `` |
| S3c | battery cells, lives cut at 0.6 of the median life | 9.9 | `` cd src/rule; RUL_SHORT=1 RUL_CUT=0.6 RUL_SLOW=1 RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18 `` |
| S5a | small networks: official test and rule on the engines | 9.0 | `` cd src/networks; python3 -B s5.py main --jobs 8 --minutes 22 `` |
| S5b | small networks: engines with an unknown failure mode | 20.5 | `` cd src/networks; python3 -B s5.py unknown --jobs 8 --minutes 22 `` |
| S4a | N-CMAPSS, the set that stayed closed until everything was fixed | 7.7 | `` cd src/closed_test; mkdir -p big out; python3 fetch.py https://filedn.eu/loXpIrTnEJNpqcMnQVXex9m/PhmDatasets/NCMAPSS.zip big/NCMAPSS.zip 14731292999 ce971aede97e824c6531c5e41e1db897 12; python3 sealed.py ncmapss --jobs 8 --splits 50 `` |
| S4c | batteries of solar home systems, the second set that stayed closed | 28.2 | `` cd src/closed_test; mkdir -p out && python3 sealed.py bboxx --jobs 8 --splits 50 --minutes 25 `` |
| S9a | engines: the replay in every single division | 7.1 | `` cd src/rule; RUL_SHORT=1 RUL_BARE=1 RUL_ONLY=used RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 18 `` |
| S9b | battery cells: the replay in every single division | 7.5 | `` cd src/rule; RUL_SHORT=1 RUL_BARE=1 RUL_CUT=0.6 RUL_SLOW=1 RUL_ONLY=used RUL_SETS=MATR,HUST python3 run.py --jobs 8 --minutes 18 `` |
| S10 | two further checks: separate halves with the chosen monitor; records that ended early, counted as another group defines them | 9.0 | `` cd src/rule; RUL_SHORT=1 RUL_HALVES=1 RUL_ONLY=used,newmode,running RUL_SETS=FD001,FD002,FD003,FD004 python3 run.py --jobs 8 --minutes 15 `` |
| S11 | engines with an unrecorded failure mode, with and without the usual cut of the remaining lives at 125 cycles | 4.4 | `` cd src/rule; bash both.sh 8 `` |
| S12 | our predictors on the halves of the nine trained models of `src/nets/` | 3.6 | `` cd src/nets/same_halves; bash run.sh 8 `` |
| 51 | the running case counted once more by a second program, with other settings | 14.6 | `` cd src/second_program; python3 fetch.py; LOADERS=. CMAPSS=cm python3 run_job.py case --jobs 4 --minutes 36 `` |
| S6 | late and never in the public predictions of another group | 2.2 | `` cd src/public_predictions; python3 -B yy_late.py --minutes 24 `` |
