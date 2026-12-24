# Our tables
Written by `export_esik_tables.py` from the files in this folder. "open": this run was not finished when the version was made.

**table related** (`table_related.csv`)

| Study | Field | Bounded quantity | Unknown failure mode | Records without failure | Decision |
|---|---|---|---|---|---|
| K. Fu et al. | engines | none | added after its failures | not used | none |
| Candès et al., Davidov et al. | survival analysis | lower limit of a life | not treated | used | none |
| Laxhammar and Falkman | surveillance | needless alarms | detected | -- | none |
| Feldman et al. | robots | missed alerts | loss bounded, simulated | -- | alert, then backup plan |
| Domingues and Ather | engines | coverage of an interval | failure measured | not used | none |
| Yeh and Yao | engines, bearings, cells | coverage of an interval | learned from few failures | not used | lower bound as threshold |
| Raszka et al. | fleet maintenance | failures in service | not treated | used, weighted | threshold |
| **This paper** | engines, cells | failures, needless calls | detected | used, any reason | threshold and monitor |

**table data** (`table_data.csv`)

| Set | Machines | Number | Life (cycles): Median | Life (cycles): Shortest | Life (cycles): Longest | Failure modes |
|---|---|---|---|---|---|---|
| FD001 | engines, one regime | 100 | 199 | 128 | 362 | one |
| FD002 | engines, six regimes | 260 | 199 | 128 | 378 | one |
| FD003 | engines, one regime | 100 | 220 | 145 | 525 | two (56, 44) |
| FD004 | engines, six regimes | 249 | 234 | 128 | 543 | two (148, 101) |
| N-CMAPSS | engines, real flights | 99 | 75 | 48 | 100 | several |
| MATR | cells, 68 protocols | 124 | 736 | 148 | 2,237 | not named |
| HUST | cells, 51 protocols | 51 | 1,747 | 1,164 | 2,344 | not named |
| BBOXX | batteries, field | 1,027 | 500 | 401 | 736 | not named |

**table rule** (`table_rule.csv`)

| Prediction | Engines, four sets, lead time 30 cycles: Unused | Engines, four sets, lead time 30 cycles: Difference | Engines, four sets, lead time 30 cycles: Fail (%) | Engines, four sets, lead time 30 cycles: Least cost (%) | Cells, two sets, lead time 5% of the median life: Unused | Cells, two sets, lead time 5% of the median life: Difference | Cells, two sets, lead time 5% of the median life: Fail (%) | Cells, two sets, lead time 5% of the median life: Least cost (%) |
|---|---|---|---|---|---|---|---|---|
| nearest states | 8.3 | – | 9.6 | 19 | 61 | – | 8.3 | 50 |
| local linear fit (plane) | 8.2 | +0.0 [-0.2, +0.2] | 9.3 | 22 | 119 | +58 [+37, +79] | 8.9 | 45 |
| mean of the nearest states | 8.3 | +0.0 [-0.2, +0.3] | 9.4 | 18 | 50 | -12 [-20, -4] | 8.2 | 40 |
| whole machines, learned distance | 8.0 | -0.3 [-0.6, +0.0] | 9.7 | 20 | 42 | -20 [-29, -11] | 8.8 | 28 |
| nearest states, plain distance | 20.6 | +12.3 [+11.2, +13.5] | 9.4 | 39 | 48 | -14 [-28, -3] | 7.8 | 30 |
| whole machines, plain distance | 21.2 | +12.9 [+11.8, +14.1] | 8.5 | 44 | 37 | -25 [-35, -16] | 7.2 | 28 |
| average of similar machines | 17.0 | +8.8 [+7.9, +9.7] | 9.9 | 39 | 63 | +2 [-17, +17] | 5.5 | 33 |
| local linear fit, whole machines | 18.4 | +10.1 [+7.4, +13.5] | 8.4 | 30 | 134 | +73 [+59, +89] | 1.7 | 40 |
| boosted trees | 9.6 | +1.4 [+1.0, +1.8] | 7.6 | **17** | **29** | -32 [-58, -14] | 5.2 | **25** |
| networks | 8.0 | -0.5 [-0.8, -0.1] | 8.3 | 18 | – | – | – | – |
| age replacement | 75.7 | +67.4 [+62.2, +73.1] | 9.8 | 109 | 427 | +365 [+307, +415] | 11.5 | 123 |
| chosen by the replay | **7.0** | -1.3 [-1.6, -1.0] | 10.0 | – | 31 | -30 [-42, -19] | 7.8 | – |

**table remedies** (`table_remedies.csv`)

| Rule | Same set: Fail (%) | Same set: Never | Same set: Unused | Other set, recorded mode: Fail (%) | Other set, recorded mode: Never | Other set, recorded mode: Unused | Other set, unrecorded mode: Fail (%) | Other set, unrecorded mode: Never | Other set, unrecorded mode: Unused |
|---|---|---|---|---|---|---|---|---|---|
| threshold alone | 9.1 [5.8, 12.6] | 0 | 4.9 | 9.8 [6.6, 13.2] | 0 | 5.0 | 98.3 [96.5, 99.8] | 80 | 93 |
| level of 5 percent | 4.8 [2.5, 7.4] | 0 | 6.3 | 2.9 [1.1, 5.0] | 0 | 6.4 | 98.3 [96.6, 99.8] | 79 | 93 |
| slack of 5 cycles | 1.1 [0.1, 2.4] | 0 | 9.3 | 0.9 [0.0, 2.2] | 0 | 9.5 | 98.2 [96.2, 99.8] | 78 | 95 |
| monitor | 8.3 [5.3, 11.8] | 0 | 7.6 | 9.4 [6.2, 12.8] | 0 | 6.3 | 0.0 [0.0, 2.5] | 0 | 145 |
| slack and monitor | 1.1 [0.1, 2.4] | 0 | 11.5 | 0.4 [0.0, 1.1] | 0 | 10.4 | 0.0 [0.0, 2.5] | 0 | 145 |
| threshold or age limit | 2.9 [1.1, 4.9] | 0 | 53.5 | 1.7 [0.5, 3.3] | 0 | 59.3 | 0.0 [0.0, 2.5] | 0 | 144 |
| age replacement | 7.9 [4.7, 11.2] | 0 | 56.3 | 8.2 [4.7, 12.2] | 0 | 63.3 | 0.0 [0.0, 2.5] | 0 | 144 |

**table check** (`table_check.csv`)

| Monitor | Fail (%) | Life (%) | Needless calls (%): Same set | Needless calls (%): Other set | Price |
|---|---|---|---|---|---|
| no monitor | 96.6 [94.7, 98.4] | – | – | – | – |
| scaled distance | 0.0 [0.0, 1.1] | 48 | 5.8 | 3.8 | 4.4 |
| distance without scaling | 6.7 [4.3, 9.4] | 57 | 3.5 | 3.0 | 0.6 |
| Mahalanobis distance | 2.6 [1.6, 3.8] | 50 | 2.7 | 1.6 | 1.5 |
| residual chart | 4.1 [2.7, 5.6] | 55 | 3.3 | 2.2 | 2.3 |
| scaled distance, absolute | 0.0 [0.0, 1.1] | 10 | 4.9 | 5.7 | – |
| without scaling, absolute | 0.0 [0.0, 1.1] | 15 | 3.8 | 3.6 | 2.0 |
| isolation forest | 4.7 [2.9, 6.6] | 40 | 2.5 | 4.1 | – |
| spread of networks | 72.2 [68.9, 75.5] | 55 | 3.3 | 2.8 | 3.3 |
| age limit | 31.0 [26.5, 35.9] | 53 | – | – | 62.3 |

**table running** (`table_running.csv`)

| Calibration | 43% running: Fail | 43% running: Unused | 60% running: Fail | 60% running: Unused | Old age rule: Fail | Old age rule: Unused | Older predictor: Fail | Older predictor: Unused |
|---|---|---|---|---|---|---|---|---|
| all lives known | 10.6 | 18 | 10.2 | 21 | 9.7 | 27 | 9.6 | 22 |
| failed alone | 9.3 | 18 | 7.5 | 22 | 9.0 | 29 | 9.3 | 22 |
| all, cautious score | 0.0 | 173 | 0.0 | 176 | 0.0 | 172 | 0.0 | 173 |
| early entrants | 10.8 | 24 | 5.3 | 51 | 0.2 | 74 | 0.5 | 50 |
| with age limit | 11.5 | 26 | 8.3 | 44 | 9.3 | 38 | 0.5 | 50 |
| after Raszka et al. | 11.6 | 25 | 9.1 | 43 | 9.2 | 38 | 0.9 | 55 |

**table forms** (`table_forms.csv`)

| Form of the calibration | Bound (%) | Fail (%) | Highest (%) | Unused |
|---|---|---|---|---|
| leave-one-out, main comparison | none | 9.6 | 11 | 8.3 |
| leave-one-out, rank for 95% confidence | none | 5.4 | 7 | 10.9 |
| leave-one-out with monitor | none | 9.3 | 11 | 12.5 |
| separate halves | 10 | 8.4 | 10 | 13.1 |
| halves with monitor, separate limits | 10 | 8.2 | 10 | 15.4 |
| halves with monitor, joint calibration | 10 | 8.2 | 10 | 15.4 |

**table sealed** (`table_sealed.csv`)

| Rule | Recorded components: Fail (%) | Recorded components: Unused | Unrecorded component: Fail (%) | Unrecorded component: Never | Unrecorded component: Unused |
|---|---|---|---|---|---|
| threshold alone | 10.0 [5.9, 14.7] | 6.5 | 35.1 [24.3, 45.9] | 24 | 20 |
| monitor, scaled distance | 8.9 [5.0, 13.5] | 6.5 | 2.7 [0.0, 6.8] | 1 | 35 |
| monitor, without scaling | 9.7 [5.7, 14.3] | 6.4 | 5.4 [1.4, 10.8] | 1 | 18 |
| threshold or age limit | 2.3 [0.6, 4.6] | 20.1 | 0.0 [0.0, 4.9] | 0 | 21 |
| boosted trees | 9.9 [5.8, 14.7] | 7.2 | 36.5 [25.7, 47.3] | 35 | 10 |
| age replacement | 9.3 [4.3, 14.8] | 21.1 | 10.8 [4.1, 18.9] | 4 | 17 |

**table accuracy** (`table_accuracy.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 10.2 | 10.1 | 10.6 | 11.8 |
| mean of the nearest states | 10.4 | 10.6 | 12.8 | 10.9 |
| average of similar machines | 14.2 | 14.2 | 16.6 | 14.8 |
| boosted trees | 10.3 | 10.1 | 9.1 | 11.2 |
| networks | 10.2 | 9.8 | 10.5 | 11.1 |
| Qin et al. | 9.5 | 10.9 | 9.2 | 11.2 |
| Akbari Pour et al. | 10.8 | 11.6 | 10.8 | 12.4 |
| Zhang et al. | 10.3 | 16.2 | 10.2 | 18.7 |

**tableS accuracy** (`tableS_accuracy.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 11.5 | 22.7 | 12.2 | 24.5 |
| mean of the nearest states | 11.6 | 22.8 | 14.3 | 23.6 |
| average of similar machines | 15.6 | 27.5 | 17.9 | 27.3 |
| boosted trees | 11.5 | 22.3 | 10.8 | 23.9 |
| networks | 11.4 | 22.5 | 12.4 | 24.3 |
| smallest possible error | 3.7 | 18.3 | 4.7 | 19.5 |

**tableS challenge** (`tableS_challenge.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 165 | 524 | 225 | 675 |
| mean of the nearest states | 171 | 677 | 1,227 | 597 |
| average of similar machines | 274 | 747 | 1,433 | 973 |
| boosted trees | 150 | 602 | 193 | 635 |

**tableS engines** (`tableS_engines.csv`)

| Set | Prediction or rule | Unused cycles at a lead time of: 10 | Unused cycles at a lead time of: 20 | Unused cycles at a lead time of: 30 | Unused cycles at a lead time of: 40 | Unused cycles at a lead time of: 50 | Unused cycles at a lead time of: 60 | Fails in service at a lead time of: 10 | Fails in service at a lead time of: 20 | Fails in service at a lead time of: 30 | Fails in service at a lead time of: 40 | Fails in service at a lead time of: 50 | Fails in service at a lead time of: 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | nearest states | 4.5 | 4.4 | 4.7 | 5.9 | 8.2 | 14.1 | 8.5 | 9.6 | 9.4 | 8.2 | 9.4 | 9.8 |
|  | local linear fit (plane) | 2.7 | 3.6 | 3.9 | 5.4 | 8.5 | 15.5 | 8.8 | 9.9 | 8.9 | 10.2 | 9.2 | 9.2 |
|  | mean of the nearest states | 5.0 | 4.7 | 4.9 | 5.8 | 8.3 | 13.8 | 8.2 | 10.6 | 10.5 | 8.8 | 9.5 | 10.2 |
|  | whole machines, learned distance | 4.0 | 4.3 | 4.7 | 5.8 | 8.4 | 15.3 | 8.5 | 8.5 | 10.2 | 8.5 | 10.5 | 13.8 |
|  | nearest states, plain distance | 11.8 | 16.1 | 20.7 | 28.5 | 38.6 | 46.6 | 11.2 | 7.5 | 9.8 | 8.2 | 7.2 | 8.0 |
|  | whole machines, plain distance | 10.7 | 15.9 | 20.9 | 32.0 | 39.8 | 47.7 | 8.8 | 12.0 | 9.8 | 9.5 | 6.2 | 7.2 |
|  | average of similar machines | 6.9 | 11.6 | 14.5 | 19.8 | 29.5 | 46.9 | 8.5 | 11.8 | 12.8 | 10.2 | 9.0 | 10.5 |
|  | local linear fit, whole machines | 10.1 | 11.2 | 12.6 | 13.7 | 16.2 | 22.4 | 15.5 | 11.8 | 11.8 | 11.8 | 9.0 | 9.5 |
|  | boosted trees | 6.2 | 7.0 | 8.3 | 9.8 | 10.8 | 16.4 | 10.8 | 10.5 | 9.2 | 5.8 | 9.2 | 9.0 |
|  | age replacement | 59.9 | 59.9 | 59.9 | 59.9 | 59.9 | 59.9 | 9.2 | 9.2 | 9.2 | 9.2 | 9.2 | 9.2 |
|  | score after Raszka et al. | 4.4 | 4.7 | 5.1 | 6.0 | 9.0 | 17.2 | 7.5 | 7.9 | 8.1 | 9.5 | 12.4 | 10.8 |
|  | lower bound after Yeh and Yao | 3.6 | 3.9 | 4.5 | 6.6 | 11.3 | 18.4 | 12.4 | 12.8 | 10.4 | 8.8 | 8.6 | 9.1 |
| FD002 | nearest states | 3.6 | 4.2 | 6.1 | 8.8 | 14.1 | 19.9 | 8.6 | 10.4 | 9.7 | 9.2 | 9.5 | 9.8 |
|  | local linear fit (plane) | 3.3 | 4.0 | 5.8 | 8.9 | 14.2 | 20.2 | 8.7 | 10.7 | 9.9 | 9.0 | 9.5 | 9.5 |
|  | mean of the nearest states | 5.0 | 5.3 | 7.1 | 8.7 | 13.1 | 18.0 | 9.3 | 8.8 | 9.2 | 10.3 | 9.3 | 9.4 |
|  | whole machines, learned distance | 4.8 | 4.9 | 6.8 | 8.3 | 14.6 | 19.7 | 9.4 | 10.6 | 9.0 | 11.8 | 8.7 | 8.1 |
|  | nearest states, plain distance | 8.8 | 11.5 | 17.9 | 25.4 | 38.1 | 46.2 | 9.4 | 8.6 | 8.0 | 8.0 | 6.5 | 7.3 |
|  | whole machines, plain distance | 8.6 | 12.2 | 19.5 | 26.4 | 39.0 | 45.3 | 9.4 | 8.6 | 7.8 | 8.1 | 6.3 | 9.1 |
|  | average of similar machines | 6.8 | 10.6 | 16.4 | 26.3 | 39.5 | 53.2 | 9.4 | 9.2 | 7.6 | 6.7 | 6.9 | 7.7 |
|  | local linear fit, whole machines | 6.9 | 8.1 | 11.1 | 12.2 | 16.6 | 21.5 | 8.0 | 9.2 | 9.7 | 10.8 | 9.1 | 9.1 |
|  | boosted trees | 4.8 | 5.3 | 7.1 | 9.1 | 12.5 | 16.0 | 9.2 | 10.0 | 8.8 | 7.7 | 9.7 | 8.7 |
|  | age replacement | 61.4 | 61.4 | 61.4 | 61.4 | 61.4 | 61.4 | 9.1 | 9.1 | 9.1 | 9.1 | 9.1 | 9.1 |
|  | score after Raszka et al. | 3.6 | 4.2 | 5.6 | 8.4 | 14.7 | 19.0 | 9.3 | 10.4 | 11.4 | 9.9 | 9.2 | 9.7 |
|  | lower bound after Yeh and Yao | 3.3 | 4.3 | 6.2 | 9.1 | 13.7 | 17.4 | 11.0 | 9.8 | 8.6 | 7.9 | 9.8 | 10.8 |
| FD003 | nearest states | 6.2 | 8.0 | 9.8 | 12.5 | 17.0 | 21.9 | 5.5 | 6.5 | 8.0 | 10.2 | 9.5 | 10.9 |
|  | local linear fit (plane) | 6.1 | 8.4 | 10.0 | 11.9 | 15.7 | 20.4 | 7.5 | 7.2 | 10.1 | 11.5 | 10.0 | 11.1 |
|  | mean of the nearest states | 5.3 | 7.1 | 10.0 | 14.4 | 19.8 | 26.2 | 6.2 | 8.5 | 8.1 | 9.2 | 9.4 | 10.6 |
|  | whole machines, learned distance | 4.7 | 6.7 | 8.9 | 14.6 | 19.6 | 26.4 | 6.5 | 8.8 | 8.5 | 10.0 | 9.2 | 9.0 |
|  | nearest states, plain distance | 12.7 | 17.5 | 21.6 | 28.1 | 37.0 | 46.1 | 7.8 | 6.5 | 10.0 | 9.5 | 9.0 | 9.8 |
|  | whole machines, plain distance | 11.4 | 16.7 | 21.4 | 28.8 | 32.7 | 43.6 | 7.8 | 7.2 | 7.5 | 7.5 | 9.8 | 11.5 |
|  | average of similar machines | 8.2 | 12.3 | 17.8 | 24.1 | 37.8 | 48.0 | 5.2 | 6.8 | 10.0 | 7.8 | 7.8 | 8.5 |
|  | local linear fit, whole machines | 24.1 | 26.8 | 32.6 | 36.5 | 40.9 | 47.0 | 8.0 | 6.8 | 6.5 | 7.5 | 8.2 | 8.5 |
|  | boosted trees | 7.7 | 8.6 | 11.0 | 12.0 | 14.5 | 19.8 | 12.2 | 8.0 | 4.5 | 5.5 | 7.8 | 7.0 |
|  | age replacement | 91.6 | 91.6 | 91.6 | 91.6 | 91.6 | 91.6 | 8.2 | 8.2 | 8.2 | 8.2 | 8.2 | 8.2 |
|  | score after Raszka et al. | 6.1 | 9.4 | 12.1 | 15.4 | 18.3 | 26.1 | 6.5 | 6.8 | 8.0 | 10.6 | 9.2 | 10.4 |
|  | lower bound after Yeh and Yao | 6.5 | 8.0 | 9.8 | 12.1 | 14.8 | 17.9 | 5.0 | 7.9 | 9.9 | 14.4 | 16.8 | 21.0 |
| FD004 | nearest states | 11.1 | 11.2 | 12.4 | 14.8 | 18.2 | 23.4 | 8.9 | 9.5 | 10.3 | 10.4 | 10.8 | 11.3 |
|  | local linear fit (plane) | 11.9 | 11.8 | 13.2 | 15.5 | 18.8 | 24.0 | 8.4 | 9.1 | 8.6 | 10.0 | 9.7 | 10.6 |
|  | mean of the nearest states | 9.2 | 9.7 | 11.2 | 14.3 | 17.6 | 22.9 | 9.2 | 9.4 | 9.7 | 10.9 | 12.5 | 13.1 |
|  | whole machines, learned distance | 10.1 | 9.6 | 11.4 | 14.1 | 18.7 | 26.4 | 8.0 | 10.9 | 10.7 | 13.2 | 12.4 | 10.8 |
|  | nearest states, plain distance | 13.0 | 16.6 | 22.2 | 29.1 | 35.6 | 43.4 | 9.9 | 9.6 | 10.3 | 9.3 | 10.5 | 11.3 |
|  | whole machines, plain distance | 13.8 | 16.9 | 23.0 | 28.8 | 35.3 | 45.4 | 8.7 | 8.7 | 8.9 | 9.7 | 10.5 | 10.0 |
|  | average of similar machines | 11.9 | 15.2 | 19.4 | 26.1 | 37.5 | 45.1 | 10.7 | 10.7 | 10.7 | 11.3 | 10.4 | 10.1 |
|  | local linear fit, whole machines | 14.7 | 15.9 | 17.3 | 20.2 | 25.3 | 31.9 | 8.1 | 6.0 | 6.1 | 7.5 | 9.5 | 8.0 |
|  | boosted trees | 10.9 | 11.5 | 12.2 | 14.6 | 16.7 | 22.0 | 8.9 | 6.9 | 6.9 | 9.7 | 11.9 | 10.9 |
|  | age replacement | 89.9 | 89.9 | 89.9 | 89.9 | 89.9 | 89.9 | 11.3 | 11.3 | 11.3 | 11.3 | 11.3 | 11.3 |
|  | score after Raszka et al. | 10.9 | 11.2 | 12.2 | 15.1 | 18.4 | 24.2 | 8.5 | 10.3 | 9.7 | 10.1 | 11.1 | 11.4 |
|  | lower bound after Yeh and Yao | 10.7 | 11.2 | 12.1 | 13.8 | 16.5 | 19.8 | 9.7 | 9.9 | 9.2 | 11.8 | 14.3 | 19.4 |

**tableS cells** (`tableS_cells.csv`)

| Set | Prediction or rule | Unused cycles: 2.5% | Unused cycles: 5% | Unused cycles: 10% | Unused cycles: 20% | Fails in service: 2.5% | Fails in service: 5% | Fails in service: 10% | Fails in service: 20% |
|---|---|---|---|---|---|---|---|---|---|
| MATR | nearest states | 56 | 77 | 92 | 154 | 5.0 | 7.4 | 8.9 | 6.0 |
|  | local linear fit (plane) | 59 | 73 | 91 | 166 | 7.3 | 11.3 | 12.6 | 9.6 |
|  | mean of the nearest states | 38 | 53 | 67 | 153 | 3.8 | 7.0 | 6.4 | 6.6 |
|  | whole machines, learned distance | 26 | 44 | 60 | 147 | 5.3 | 8.6 | 8.5 | 9.5 |
|  | nearest states, plain distance | 42 | 54 | 78 | 152 | 3.7 | 9.3 | 10.1 | 6.8 |
|  | whole machines, plain distance | 25 | 44 | 68 | 138 | 5.3 | 10.8 | 9.4 | 9.4 |
|  | average of similar machines | 30 | 45 | 64 | 142 | 4.5 | 6.1 | 8.1 | 9.2 |
|  | local linear fit, whole machines | 141 | 138 | 122 | 179 | 1.7 | 1.8 | 3.2 | 3.9 |
|  | boosted trees | 12 | 21 | 31 | 64 | 5.5 | 6.8 | 8.5 | 5.7 |
|  | age replacement | 370 | 370 | 370 | 369 | 16.3 | 16.3 | 16.3 | 15.0 |
|  | score after Raszka et al. | 74 | 86 | 119 | 171 | 5.7 | 4.7 | 11.1 | 7.3 |
|  | lower bound after Yeh and Yao | 87 | 95 | 107 | 144 | 6.3 | 2.9 | 4.4 | 11.4 |
| HUST | nearest states | 51 | 46 | 51 | 89 | 8.0 | 9.3 | 6.4 | 5.5 |
|  | local linear fit (plane) | 134 | 166 | 191 | 247 | 8.3 | 6.4 | 9.6 | 7.7 |
|  | mean of the nearest states | 51 | 46 | 51 | 89 | 8.0 | 9.3 | 6.4 | 5.5 |
|  | whole machines, learned distance | 37 | 40 | 48 | 74 | 6.1 | 9.0 | 9.0 | 6.4 |
|  | nearest states, plain distance | 47 | 41 | 59 | 111 | 5.8 | 6.4 | 5.1 | 6.4 |
|  | whole machines, plain distance | 19 | 30 | 53 | 101 | 2.2 | 3.5 | 3.9 | 5.5 |
|  | average of similar machines | 63 | 82 | 95 | 130 | 6.1 | 4.8 | 5.1 | 4.8 |
|  | local linear fit, whole machines | 166 | 131 | 113 | 107 | 1.9 | 1.6 | 3.9 | 3.9 |
|  | boosted trees | 47 | 38 | 47 | 61 | 9.6 | 3.5 | 2.9 | 5.8 |
|  | age replacement | 483 | 483 | 483 | 483 | 6.7 | 6.7 | 6.7 | 6.7 |
|  | score after Raszka et al. | 79 | 67 | 66 | 163 | 8.7 | 6.4 | 8.0 | 9.6 |
|  | lower bound after Yeh and Yao | 47 | 62 | 62 | 77 | 12.2 | 7.7 | 8.0 | 20.2 |

**tableS unknown** (`tableS_unknown.csv`)

| Case | Prediction | Fail (%) | Never (%) | Unused |
|---|---|---|---|---|
| FD001 to FD003 | nearest states | 100.0 | 100.0 | – |
|  | local linear fit (plane) | 100.0 | 100.0 | – |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | average of similar machines | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 72.0 | 68.9 | 116.6 |
|  | boosted trees | 100.0 | 100.0 | – |
|  | age replacement | 0.0 | 0.0 | 149.8 |
| FD002 to FD004 | nearest states | 97.5 | 71.5 | 93.1 |
|  | local linear fit (plane) | 97.5 | 71.5 | 93.1 |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | average of similar machines | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 77.6 | 69.0 | 44.0 |
|  | boosted trees | 98.0 | 74.3 | 88.0 |
|  | age replacement | 0.0 | 0.0 | 141.8 |
| FD003: first mode recorded, second new | nearest states | 100.0 | 100.0 | – |
|  | local linear fit (plane) | 100.0 | 100.0 | – |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | average of similar machines | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 75.0 | 71.2 | 99.6 |
|  | boosted trees | 100.0 | 96.2 | – |
|  | age replacement | 0.0 | 0.0 | 147.7 |
| FD003: second mode recorded, first new | nearest states | 100.0 | 100.0 | – |
|  | local linear fit (plane) | 100.0 | 99.7 | – |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | average of similar machines | 100.0 | 83.3 | – |
|  | whole machines, learned distance | 100.0 | 98.8 | – |
|  | local linear fit, whole machines | 100.0 | 95.8 | – |
|  | boosted trees | 100.0 | 100.0 | – |
|  | age replacement | 62.5 | 24.4 | 44.0 |
| FD004: first mode recorded, second new | nearest states | 99.8 | 97.0 | 68.0 |
|  | local linear fit (plane) | 99.5 | 93.2 | 101.0 |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | average of similar machines | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 88.9 | 77.5 | 62.7 |
|  | boosted trees | 97.3 | 60.1 | 94.1 |
|  | age replacement | 0.0 | 0.0 | 140.8 |
| FD004: second mode recorded, first new | nearest states | 92.2 | 71.2 | 6.3 |
|  | local linear fit (plane) | 91.9 | 71.0 | 7.3 |
|  | mean of the nearest states | 92.9 | 71.6 | 5.7 |
|  | average of similar machines | 78.2 | 56.3 | 11.8 |
|  | whole machines, learned distance | 92.8 | 71.6 | 5.3 |
|  | local linear fit, whole machines | 84.7 | 64.2 | 14.1 |
|  | boosted trees | 91.4 | 69.4 | 8.0 |
|  | age replacement | 50.7 | 21.3 | 53.5 |

**tableS monitors** (`tableS_monitors.csv`)

| Case | Monitor | Fail (%) | Life at call (%) | Unused | Needless (%) |
|---|---|---|---|---|---|
| FD001 to FD003 | scaled distance | 0.0 | 35 | 174.0 | 8.3 |
|  | distance without scaling | 0.0 | 40 | 156.2 | 5.8 |
|  | scaled distance, absolute | 0.0 | 8 | 252.3 | 5.0 |
|  | distance without scaling, absolute | 0.0 | 11 | 242.7 | 0.8 |
|  | Mahalanobis distance | 0.0 | 36 | 169.6 | 3.3 |
|  | residual chart | 0.0 | 43 | 147.4 | 2.5 |
|  | isolation forest | 0.0 | 13 | 238.2 | 1.7 |
|  | age limit instead of a monitor | 0.0 | 45 | 149.8 | – |
| FD002 to FD004 | scaled distance | 0.0 | 46 | 131.9 | 3.9 |
|  | distance without scaling | 0.0 | 52 | 112.9 | 2.6 |
|  | scaled distance, absolute | 0.0 | 9 | 239.1 | 5.8 |
|  | distance without scaling, absolute | 0.0 | 9 | 240.1 | 5.1 |
|  | Mahalanobis distance | 0.0 | 47 | 129.6 | 2.6 |
|  | residual chart | 0.0 | 47 | 129.1 | 4.5 |
|  | isolation forest | 0.0 | 14 | 226.6 | 3.2 |
|  | age limit instead of a monitor | 0.0 | 44 | 141.8 | – |
| FD003: first mode recorded, second new | scaled distance | 0.0 | 31 | 185.8 | 6.1 |
|  | distance without scaling | 0.0 | 45 | 140.7 | 1.5 |
|  | scaled distance, absolute | 0.0 | 8 | 253.3 | 13.6 |
|  | distance without scaling, absolute | 0.0 | 17 | 224.0 | 3.0 |
|  | Mahalanobis distance | 0.0 | 33 | 178.4 | 3.0 |
|  | residual chart | 0.0 | 31 | 183.4 | 4.5 |
|  | isolation forest | 0.0 | 24 | 205.4 | 6.1 |
|  | age limit instead of a monitor | 0.0 | 45 | 147.7 | – |
| FD003: second mode recorded, first new | scaled distance | 0.0 | 60 | 51.6 | 3.7 |
|  | distance without scaling | 42.0 | 78 | 18.3 | 0.0 |
|  | scaled distance, absolute | 0.0 | 12 | 148.7 | 0.0 |
|  | distance without scaling, absolute | 0.0 | 33 | 102.9 | 0.0 |
|  | Mahalanobis distance | 16.4 | 71 | 31.2 | 3.7 |
|  | residual chart | 19.6 | 71 | 30.4 | 3.7 |
|  | isolation forest | 8.9 | 53 | 64.3 | 0.0 |
|  | age limit instead of a monitor | 62.5 | 71 | 44.0 | – |
| FD004: first mode recorded, second new | scaled distance | 0.0 | 46 | 130.2 | 5.8 |
|  | distance without scaling | 0.0 | 55 | 105.5 | 0.4 |
|  | scaled distance, absolute | 0.0 | 10 | 236.7 | 6.7 |
|  | distance without scaling, absolute | 0.0 | 10 | 236.6 | 4.6 |
|  | Mahalanobis distance | 0.0 | 47 | 129.0 | 2.1 |
|  | residual chart | 0.0 | 48 | 125.9 | 5.8 |
|  | isolation forest | 1.0 | 24 | 195.5 | 1.7 |
|  | age limit instead of a monitor | 0.0 | 45 | 140.8 | – |
| FD004: second mode recorded, first new | scaled distance | 0.0 | 49 | 79.9 | 3.3 |
|  | distance without scaling | 0.0 | 58 | 61.2 | 0.8 |
|  | scaled distance, absolute | 0.0 | 10 | 162.4 | 4.2 |
|  | distance without scaling, absolute | 0.0 | 11 | 160.7 | 0.8 |
|  | Mahalanobis distance | 0.0 | 52 | 74.6 | 0.8 |
|  | residual chart | 2.2 | 63 | 51.7 | 0.8 |
|  | isolation forest | 7.0 | 55 | 65.2 | 1.7 |
|  | age limit instead of a monitor | 49.5 | 69 | 52.4 | – |

**tableS first** (`tableS_first.csv`)

| Prediction or rule | Records of the new mode: 0 | Records of the new mode: 1 | Records of the new mode: 2 | Records of the new mode: 5 | Records of the new mode: 10 | Records of the new mode: 20 |
|---|---|---|---|---|---|---|
| nearest states | 98.0 | 53.6 | 56.8 | 39.9 | 31.6 | 24.8 |
| local linear fit (plane) | 97.8 | 48.4 | 48.2 | 39.3 | 35.3 | 23.3 |
| mean of the nearest states | 98.2 | 68.7 | 73.3 | 51.3 | 34.9 | 27.6 |
| average of similar machines | 94.5 | 93.8 | 53.2 | 26.2 | 20.0 | 19.9 |
| whole machines, learned distance | 98.2 | 96.4 | 61.3 | 34.8 | 27.1 | 24.1 |
| local linear fit, whole machines | 87.1 | 3.9 | 28.5 | 13.4 | 13.7 | 14.7 |
| boosted trees | 97.2 | 40.0 | 36.1 | 24.1 | 14.7 | 13.2 |
| nearest states with monitor, separate limits | 0.0 | 4.8 | 13.6 | 24.8 | 25.4 | 21.6 |
| nearest states with monitor, joint calibration | 0.0 | 4.8 | 13.6 | 25.7 | 27.6 | 21.8 |
| the same without scaling, separate limits | 10.5 | 14.1 | 23.2 | 33.1 | 28.4 | 23.4 |
| the same without scaling, joint calibration | 10.5 | 14.1 | 23.3 | 33.7 | 28.9 | 23.4 |

**tableS rare** (`tableS_rare.csv`)

| Fleet | Rare mode (%) | Its engines | Prediction | Unused | Fail, all (%) | Fail, rare mode (%) |
|---|---|---|---|---|---|---|
| FD001+FD003 | 5 | 7 | nearest states | 4.7 | 11.3 | 55.6 |
|  |  |  | local linear fit (plane) | 4.6 | 11.3 | 66.7 |
|  |  |  | mean of the nearest states | 5.7 | 7.0 | 33.3 |
|  |  |  | average of similar machines | 14.1 | 8.5 | 0.0 |
|  |  |  | whole machines, learned distance | 7.0 | 6.1 | 100.0 |
|  |  |  | boosted trees | 5.6 | 6.1 | 0.0 |
|  | 10 | 20 | nearest states | 5.8 | 10.1 | 55.6 |
|  |  |  | local linear fit (plane) | 5.5 | 8.9 | 38.9 |
|  |  |  | mean of the nearest states | 6.2 | 10.1 | 52.8 |
|  |  |  | average of similar machines | 15.7 | 4.6 | 0.0 |
|  |  |  | whole machines, learned distance | 6.7 | 9.2 | 16.7 |
|  |  |  | boosted trees | 7.7 | 9.2 | 16.7 |
|  | 20 | 38 | nearest states | 6.4 | 5.9 | 22.4 |
|  |  |  | local linear fit (plane) | 6.4 | 5.9 | 22.4 |
|  |  |  | mean of the nearest states | 6.0 | 11.0 | 23.7 |
|  |  |  | average of similar machines | 12.2 | 17.4 | 5.6 |
|  |  |  | whole machines, learned distance | 5.7 | 12.2 | 11.1 |
|  |  |  | boosted trees | 8.5 | 5.1 | 11.1 |
| FD002+FD004 | 5 | 30 | nearest states | 6.6 | 9.4 | 45.5 |
|  |  |  | local linear fit (plane) | 6.4 | 8.6 | 38.6 |
|  |  |  | mean of the nearest states | 6.9 | 11.4 | 68.2 |
|  |  |  | average of similar machines | 14.2 | 10.2 | 11.1 |
|  |  |  | whole machines, learned distance | 6.5 | 11.2 | 22.2 |
|  |  |  | boosted trees | 6.8 | 8.8 | 22.2 |
|  | 10 | 60 | nearest states | 7.2 | 10.2 | 37.1 |
|  |  |  | local linear fit (plane) | 7.2 | 9.7 | 37.1 |
|  |  |  | mean of the nearest states | 7.3 | 10.3 | 30.9 |
|  |  |  | average of similar machines | 15.0 | 11.0 | 8.3 |
|  |  |  | whole machines, learned distance | 6.8 | 9.7 | 16.7 |
|  |  |  | boosted trees | 8.5 | 6.2 | 12.5 |

**tableS running** (`tableS_running.csv`)

| Scenario | Set | Still running (%) | Calibration | Fail (%) | Unused |
|---|---|---|---|---|---|
| early end | FD001 | 41 | all lives known | 9.8 | 7 |
|  |  |  | running counted as failed, no age limit | 0.0 | 156 |
|  |  |  | with age limit, 19 early entrants | 11.9 | 20 |
|  |  |  | after Raszka et al. | 7.8 | 19 |
|  |  |  | failed machines alone | 10.3 | 7 |
|  | FD002 |  | all lives known | 9.5 | 9 |
|  |  |  | running counted as failed, no age limit | 0.0 | 151 |
|  |  |  | with age limit, 19 early entrants | 12.2 | 10 |
|  |  |  | after Raszka et al. | 14.0 | 7 |
|  |  |  | failed machines alone | 7.6 | 10 |
|  | FD003 | 46 | all lives known | 6.6 | 38 |
|  |  |  | running counted as failed, no age limit | 0.0 | 195 |
|  |  |  | with age limit, 19 early entrants | 7.1 | 56 |
|  |  |  | after Raszka et al. | 6.3 | 57 |
|  |  |  | failed machines alone | 7.1 | 34 |
|  | FD004 | 43 | all lives known | 13.6 | 19 |
|  |  |  | running counted as failed, no age limit | 0.0 | 190 |
|  |  |  | with age limit, 19 early entrants | 12.3 | 19 |
|  |  |  | after Raszka et al. | 12.7 | 18 |
|  |  |  | failed machines alone | 11.7 | 21 |
|  | MATR |  | all lives known | 7.9 | 240 |
|  |  |  | running counted as failed, no age limit | 0.0 | 602 |
|  |  |  | with age limit, 19 early entrants | 1.4 | 480 |
|  |  |  | failed machines alone | 5.0 | 277 |
|  | HUST | 40 | all lives known | 6.4 | 407 |
|  |  |  | running counted as failed, no age limit | 0.0 | 1,460 |
|  |  |  | failed machines alone | 11.8 | 405 |
| very early end | FD001 | 58 | all lives known | 7.8 | 11 |
|  |  |  | running counted as failed, no age limit | 0.0 | 156 |
|  |  |  | with age limit, 19 early entrants | 8.1 | 55 |
|  |  |  | after Raszka et al. | 9.3 | 55 |
|  |  |  | failed machines alone | 7.6 | 13 |
|  | FD002 | 60 | all lives known | 9.6 | 11 |
|  |  |  | running counted as failed, no age limit | 0.0 | 155 |
|  |  |  | with age limit, 19 early entrants | 9.2 | 14 |
|  |  |  | after Raszka et al. | 9.8 | 12 |
|  |  |  | failed machines alone | 7.7 | 12 |
|  | FD003 | 61 | all lives known | 8.3 | 42 |
|  |  |  | running counted as failed, no age limit | 0.0 | 197 |
|  |  |  | with age limit, 19 early entrants | 4.3 | 82 |
|  |  |  | after Raszka et al. | 4.0 | 82 |
|  |  |  | failed machines alone | 5.8 | 41 |
|  | FD004 | 60 | all lives known | 12.6 | 19 |
|  |  |  | running counted as failed, no age limit | 0.0 | 196 |
|  |  |  | with age limit, 19 early entrants | 8.9 | 24 |
|  |  |  | after Raszka et al. | 10.3 | 24 |
|  |  |  | failed machines alone | 7.9 | 21 |
|  | MATR | 59 | all lives known | 9.5 | 252 |
|  |  |  | running counted as failed, no age limit | 0.0 | 666 |
|  |  |  | with age limit, 19 early entrants | 0.8 | 563 |
|  |  |  | failed machines alone | 8.3 | 284 |
|  | HUST | 56 | all lives known | 3.7 | 511 |
|  |  |  | running counted as failed, no age limit | 0.0 | 1,563 |
|  |  |  | failed machines alone | 17.6 | 158 |

**tableS running 2** (`tableS_running_2.csv`)

| Scenario | Set | Still running (%) | Calibration | Fail (%) | Unused |
|---|---|---|---|---|---|
| old age rule | FD001 | 55 | all lives known | 10.3 | 9 |
|  |  |  | running counted as failed, no age limit | 0.0 | 154 |
|  |  |  | with age limit, 19 early entrants | 12.1 | 22 |
|  |  |  | after Raszka et al. | 9.8 | 22 |
|  |  |  | failed machines alone | 9.1 | 10 |
|  | FD002 | 58 | all lives known | 8.4 | 11 |
|  |  |  | running counted as failed, no age limit | 0.0 | 151 |
|  |  |  | with age limit, 19 early entrants | 11.1 | 21 |
|  |  |  | after Raszka et al. | 11.1 | 19 |
|  |  |  | failed machines alone | 10.4 | 10 |
|  | FD003 | 62 | all lives known | 6.6 | 56 |
|  |  |  | running counted as failed, no age limit | 0.0 | 194 |
|  |  |  | with age limit, 19 early entrants | 6.8 | 62 |
|  |  |  | after Raszka et al. | 6.1 | 68 |
|  |  |  | failed machines alone | 4.3 | 58 |
|  | FD004 | 59 | all lives known | 11.9 | 33 |
|  |  |  | running counted as failed, no age limit | 0.0 | 190 |
|  |  |  | with age limit, 19 early entrants | 7.2 | 46 |
|  |  |  | after Raszka et al. | 8.1 | 44 |
|  |  |  | failed machines alone | 9.4 | 37 |
|  | MATR | 62 | all lives known | 8.3 | 245 |
|  |  |  | running counted as failed, no age limit | 0.0 | 629 |
|  |  |  | with age limit, 19 early entrants | 1.6 | 484 |
|  |  |  | failed machines alone | 5.8 | 248 |
|  | HUST | 55 | all lives known | 5.9 | 437 |
|  |  |  | running counted as failed, no age limit | 0.0 | 1,460 |
|  |  |  | failed machines alone | 0.0 | 332 |
| older predictor | FD001 | 69 | all lives known | 9.8 | 9 |
|  |  |  | running counted as failed, no age limit | 0.0 | 156 |
|  |  |  | with age limit, 19 early entrants | 0.0 | 44 |
|  |  |  | after Raszka et al. | 0.5 | 47 |
|  |  |  | failed machines alone | 9.1 | 11 |
|  | FD002 | 72 | all lives known | 8.9 | 10 |
|  |  |  | running counted as failed, no age limit | 0.0 | 152 |
|  |  |  | with age limit, 19 early entrants | 0.0 | 39 |
|  |  |  | after Raszka et al. | 0.0 | 50 |
|  |  |  | failed machines alone | 7.7 | 13 |
|  | FD003 | 71 | all lives known | 6.8 | 51 |
|  |  |  | running counted as failed, no age limit | 0.0 | 197 |
|  |  |  | with age limit, 19 early entrants | 2.0 | 82 |
|  |  |  | after Raszka et al. | 2.8 | 82 |
|  |  |  | failed machines alone | 9.1 | 44 |
|  | FD004 | 72 | all lives known | 11.2 | 19 |
|  |  |  | running counted as failed, no age limit | 0.0 | 186 |
|  |  |  | with age limit, 19 early entrants | 0.6 | 36 |
|  |  |  | after Raszka et al. | 1.2 | 40 |
|  |  |  | failed machines alone | 11.2 | 21 |
|  | MATR | 71 | all lives known | 4.5 | 278 |
|  |  |  | running counted as failed, no age limit | 0.0 | 600 |
|  |  |  | with age limit, 19 early entrants | 0.8 | 501 |
|  |  |  | failed machines alone | 4.5 | 268 |
|  | HUST | 40 | all lives known | 6.4 | 407 |
|  |  |  | running counted as failed, no age limit | 0.0 | 1,460 |
|  |  |  | failed machines alone | 11.8 | 405 |

**tableS statements** (`tableS_statements.csv`)

| Block | Statement | Outcome | Held |
|---|---|---|---|
| Rule and predictors | Leave-one-out calibration lets at most two points more fail than promised, pooled over the engines and over the cells | 4.4, 9.6, and 19.8 percent of the engines and 4.4, 8.7, and 18.9 percent of the cells at promised 5, 10, and 20 | yes |
|  | At long lead times the average of similar machines leaves more unused life than the mean of the nearest states on at least five of the six sets | on 5 sets | yes |
|  | At long lead times the learned distance leaves less unused life than the plain one on at least five of the six sets, for whole machines and for nearest states | on 5 and 5 sets | yes |
|  | With the learned distance, whole machines and nearest states leave the same unused life within 20 percent | 4 percent less with whole machines | yes |
|  | The nearest states cost no more than the average of similar machines and age replacement | the average of similar machines costs less on both sets of cells | no |
|  | The error scale of Raszka et al. changes the unused life by less than 15 percent on average | 8 percent more unused life | yes |
|  | A lower bound calibrated over all cycles, after Yeh and Yao, lets the share of failures differ by five points or more between lead times on at least three of the four engine sets | on 2 of 4 sets | no |
|  | The closed form of Eq. (5) is within 30 percent or 2 cycles (cells 10) of the measured unused life in at least 85 percent of the settings | in 397 of 480 settings, between this bound and that for a failure, 70 percent | undecided |
|  | Averaged over the divisions, the replay is as close in at least 85 percent of the engine settings (found on the cells, tested on the engines) | in 648 of 648 | yes |
|  | The predictor chosen by the replay leaves at most 10 percent or 1 cycle more than the best one in at least 19 of 24 engine cases (found on the cells, tested on the engines) | in 24 of 24 | yes |
|  | In a single division the replay is as close in at least 80 percent of the engine cases | in 91 percent of 5,832 | yes |
|  | With the monitor in the joint calibration at most 12 percent fail at a promised 10 | 9.6 percent of the engines and 8.1 percent of the cells, distance without scaling | yes |
| Unrecorded and rare modes | Without a monitor at least a third of the engines with an unrecorded mode fail at a promised 10 percent | 96.6 percent | yes |
|  | The distance without scaling halves the failures in at least five of six cases | in 6 cases | yes |
|  | It misses no more of these engines than the Mahalanobis distance, the residual chart, and the isolation forest; we had expected it to be the best monitor | 6.7 percent against 2.6, 4.1, and 4.7 | no |
|  | In another set with the recorded mode the predictor with the smaller reserve loses more engines, and at least 80 percent of them are late calls | all of them are late calls; the order holds in 1 of 2 transfers | partly |
|  | A slack of five cycles halves these late calls and changes nothing for the unrecorded mode, and the monitor does the reverse | in 2 of 2 transfers | yes |
|  | Five records of the new mode halve its failures | from 98 to 40 percent with the nearest states | yes |
|  | With 5 or 10 percent of a rare second mode the plane leaves at least 20 percent less unused life than the mean | 20, 11, 6, and 0 percent less in four fleets, in the first of them with more failures | in one |
|  | With uncut lives at least 80 percent of the engines with an unrecorded mode still fail, and more life stays unused where the mode is recorded (written down after all other runs) | 95.8 percent; 10.7 instead of 8.1 cycles | yes |
| Records without a failure | Cautious score and age limit keep the share of failures within two points of the promised level in every set and scenario | up to 16.4 percent at a promised 10 | no |
|  | With half of the machines still running the age limit leaves less unused life than the cautious score | in 39 of 78 settings | no |
|  | A threshold from the failed machines alone lets at least three points more fail than promised in one scenario | 25 percent at a promised 10 | yes |
|  | The threshold after Raszka et al. lets at most 12 percent fail after the old age rule and leaves 0.8 to 1.25 times our unused life | 9.2 percent, 1.01 times | yes |
| Separate halves with the monitor | Calibrated together, they let at most 12 percent fail at a promised 10 | 8.2 percent | yes |
|  | In the five cases with at least 19 calibrating engines at most 5 percent of the engines with an unrecorded mode fail | none; 99 percent in the sixth case, with 18 engines and no limit | yes |

**tableS statements 2** (`tableS_statements_2.csv`)

| Block | Statement | Outcome | Held |
|---|---|---|---|
| N-CMAPSS | Recorded components: at most three points more fail than promised | 10.0 and 19.3 percent at promised 10 and 20, lead time 5 flights; 9.7 and 19.8 at 10 flights | yes |
|  | At most 8 percent of these engines are called by the monitor before their fault begins | no engine | yes |
|  | Unrecorded component: the monitor at least halves the failures | from 35.1 to 5.4 percent with the distance without scaling, to 2.7 with the scaled one | yes |
|  | At least 80 percent of the engines that fail are never called, and a slack of two flights saves at most 10 points | 69 percent; 1.4 points | no |
|  | Threshold and scaled monitor, calibrated together: at most three points more fail than promised | 8.9 and 17.9 percent at promised 10 and 20 | yes |
|  | The replay is within 30 percent or 2 flights in at least 10 of 12 settings | in 12 of 12 | yes |
|  | The predictor chosen by the replay leaves at most 10 percent or 1 flight more than the best one in at least 3 of 4 settings | in 4 of 4 | yes |
| BBOXX | The rule with the age limit lets at most three points more fail than promised | 8.9 and 7.4 percent at a promised 10, 25.7 and 23.6 at 20 | no |
|  | It leaves fewer days unused than the best fixed age with the same share of failures | in 4 of 4 settings | yes |
|  | A threshold from the repaired batteries alone calls at least 10 points more of the running batteries | 8.2 points in the first setting | no |

**tableS files** (`tableS_files.csv`)

| File | Engines | Failing components | Threshold alone | With monitor |
|---|---|---|---|---|
| DS01 | 10 | high-pressure turbine | 10 | 10 |
| DS02 | 9 | high-pressure turbine, low-pressure turbine | 0 | 0 |
| DS03 | 15 | high-pressure turbine, low-pressure turbine | 0 | 0 |
| DS04 | 10 | fan | 20 | 0 |
| DS05 | 10 | high-pressure compressor | 100 | 0 |
| DS06 | 10 | high-pressure compressor, low-pressure compressor | 100 | 0 |
| DS07 | 10 | low-pressure turbine | 30 | 10 |
| DS08a | 15 | all five | – | – |
| DS08c | 10 | all five | – | – |

**tableS sealed** (`tableS_sealed.csv`)

| Rule | Recorded, 5 flights: Fail | Recorded, 5 flights: Unused | Recorded, 10 flights: Fail | Recorded, 10 flights: Unused | Unrecorded, 5 flights: Fail | Unrecorded, 5 flights: Unused | Unrecorded, 10 flights: Fail | Unrecorded, 10 flights: Unused |
|---|---|---|---|---|---|---|---|---|
| nearest states | 10.0 | 6.5 | 9.7 | 7.0 | 35.1 | 20.0 | 33.8 | 21.3 |
| local linear fit (plane) | 10.8 | 8.3 | 10.2 | 9.0 | 36.5 | 23.7 | 28.4 | 31.5 |
| mean of the nearest states | 9.9 | 6.4 | 9.6 | 6.9 | 36.5 | 13.3 | 39.2 | 16.9 |
| boosted trees | 9.9 | 7.2 | 5.9 | 7.8 | 36.5 | 10.1 | 40.5 | 12.5 |
| age replacement | 9.3 | 21.1 | 9.3 | 21.1 | 10.8 | 16.5 | 10.8 | 16.5 |
| nearest states, slack of 1 flight | 8.2 | 7.4 | 7.2 | 7.8 | 35.1 | 21.2 | 32.4 | 23.0 |
| nearest states, slack of 2 flights | 6.2 | 8.2 | 5.5 | 8.6 | 33.8 | 22.2 | 29.7 | 23.4 |
| with monitor, scaled distance | 8.9 | 6.5 | 9.0 | 7.4 | 2.7 | 34.8 | 2.7 | 34.2 |
| with monitor, distance without scaling | 9.7 | 6.4 | 9.6 | 6.9 | 5.4 | 17.7 | 5.4 | 18.9 |
| with monitor, Mahalanobis distance | 9.7 | 6.5 | 9.5 | 7.1 | 5.4 | 32.7 | 5.4 | 32.1 |
| with monitor, residual chart | 9.4 | 7.4 | 9.3 | 7.9 | 1.4 | 32.8 | 2.7 | 30.2 |
| threshold or age limit | 2.3 | 20.1 | 2.6 | 20.2 | 0.0 | 20.8 | 0.0 | 21.8 |
| boosted trees with monitor, scaled distance | 8.2 | 7.2 | 6.3 | 7.6 | 1.4 | 34.1 | 1.4 | 34.0 |
| boosted trees with monitor, without scaling | 9.0 | 7.2 | 6.6 | 7.3 | 2.7 | 13.0 | 5.4 | 14.6 |
| threshold equal to the lead time | 83.8 | 1.8 | 74.8 | 2.2 | 67.6 | 17.6 | 37.8 | 10.4 |

**tableS bboxx** (`tableS_bboxx.csv`)

| Rule | 28 days, 10 percent: Fail | 28 days, 10 percent: Unused | 28 days, 20 percent: Fail | 28 days, 20 percent: Unused | 56 days, 10 percent: Fail | 56 days, 10 percent: Unused | 56 days, 20 percent: Fail | 56 days, 20 percent: Unused |
|---|---|---|---|---|---|---|---|---|
| nearest states, early entrants, age limit | 8.9 | 74.7 | 25.7 | 58.6 | 7.4 | 77.2 | 23.6 | 63.8 |
| the same, with separate halves | 12.5 | 71.8 | 20.7 | 65.4 | 10.2 | 75.2 | 17.6 | 70.2 |
| nearest states, all batteries, cautious score | 0.6 | 98.6 | 2.2 | 88.9 | 0.0 | 96.2 | 1.0 | 89.3 |
| nearest states, repaired batteries alone | 5.3 | 80.1 | 11.9 | 70.1 | 5.4 | 78.9 | 11.7 | 70.9 |
| boosted trees, early entrants, age limit | 15.4 | 63.2 | 23.1 | 54.2 | 10.0 | 71.4 | 19.4 | 61.3 |
| age replacement | 9.7 | 95.0 | 19.8 | 79.8 | 10.0 | 81.3 | 19.4 | 72.7 |

**tableS runs** (`tableS_runs.csv`)

| Run | Content | Minutes | Processor |
|---|---|---|---|
| S1 | rule on the engine sets, all predictors; test engines | 16 | AMD EPYC 7B12 |
| S2 | unknown failure modes, first failures, rare modes | 25 | AMD EPYC 7B12 |
| S3a | cells with uncut lives; cells still running | 12 | AMD EPYC 7B12 |
| S3b | engines still running | 4 | AMD EPYC 7B12 |
| S3c | rule on the cells, all predictors | 10 | AMD EPYC 7B12 |
| S5a | networks on the engine sets | 9 | AMD EPYC 7B12 |
| S5b | networks under unknown failure modes | 20 | AMD EPYC 7B12 |
| S4a | N-CMAPSS, opened last | 8 | AMD EPYC 7B12 |
| S4c | BBOXX, opened last | 28 | AMD EPYC 7B12 |
| S9a | replay in every single division, engines | 7 | AMD EPYC 7B12 |
| S9b | replay in every single division, cells | 8 | AMD EPYC 7B12 |
| S10 | separate halves with the monitor; threshold after Raszka et al. | 9 | AMD EPYC 7B12 |
| S11 | unknown failure modes with uncut lives | 4 | AMD EPYC 7B12 |
