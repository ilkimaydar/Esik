# Our tables
Written by `export_esik_tables.py` from the files in this folder.

**what the nearest studies bound, and what they assume** (`table_related.csv`)

| Study | Field | Bounded quantity | Unknown failure mode | Records without failure | Decision |
|---|---|---|---|---|---|
| K. Fu et al. | engines | none | added after its failures | not used | none |
| Candès et al., Davidov et al. | survival analysis | lower limit of a life | not treated | used | none |
| Laxhammar and Falkman | surveillance | needless alarms | detected | -- | none |
| Feldman et al. | robots | missed alerts | loss bounded, simulated | -- | alert, then backup plan |
| Domingues and Ather | engines | coverage of an interval | failure measured | not used | none |
| Yeh and Yao | engines, bearings, cells | coverage of an interval | learned from few failures | not used | lower bound as threshold |
| Susto et al. | semiconductor tools | none | not treated | not used | lowest expected cost |
| Raszka et al. | fleet maintenance | failures in service | not treated | used, weighted | threshold |
| **Esik** | engines, cells | failures, needless calls | detected | used, any reason | threshold and monitor |

**the machines: number, length of life, failure modes** (`table_data.csv`)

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

**the rule at a promised level of ten percent with different predictions: unused life, failures, extra cost** (`table_rule.csv`)

| Prediction | Engines, four sets, lead time 30 cycles: Unused | Engines, four sets, lead time 30 cycles: Difference | Engines, four sets, lead time 30 cycles: Fail (%) | Engines, four sets, lead time 30 cycles: Extra cost (%) | Cells, two sets, lead time 5% of the median life: Unused | Cells, two sets, lead time 5% of the median life: Difference | Cells, two sets, lead time 5% of the median life: Fail (%) | Cells, two sets, lead time 5% of the median life: Extra cost (%) |
|---|---|---|---|---|---|---|---|---|
| nearest states | 8.3 | – | 9.6 | 21 | 61 | – | 8.3 | 50 |
| local linear fit (plane) | 8.1 | -0.2 [-0.3, 0.0] | 9.1 | 21 | 119 | 58 [37, 79] | 8.9 | 45 |
| mean of the nearest states | 8.3 | 0.1 [-0.2, 0.3] | 9.8 | 21 | 50 | -12 [-20, -4] | 8.2 | 40 |
| whole machines, learned distance | 8.1 | -0.2 [-0.5, 0.2] | 10.5 | 25 | 42 | -20 [-29, -11] | 8.8 | 28 |
| nearest states, plain distance | 20.8 | 12.6 [11.4, 13.7] | 10.2 | 50 | 48 | -14 [-28, -3] | 7.8 | 30 |
| whole machines, plain distance | 21.4 | 13.1 [12.0, 14.3] | 9.2 | 51 | 37 | -25 [-35, -16] | 7.2 | 28 |
| machine average | 17.0 | 8.8 [7.9, 9.6] | 10.5 | 37 | 63 | 2 [-17, 17] | 5.5 | 33 |
| local linear fit, whole machines | 18.8 | 10.6 [8.4, 13.2] | 9.1 | 31 | 134 | 73 [59, 89] | 1.7 | 40 |
| boosted trees | 9.5 | 1.2 [0.8, 1.6] | 8.0 | 19 | **29** | -32 [-58, -14] | 5.2 | **25** |
| networks | 8.0 | -0.5 [-0.8, -0.1] | 8.3 | **18** | – | – | – | – |
| age replacement | 75.7 | 67.5 [62.2, 73.1] | 9.4 | 111 | 427 | 365 [307, 415] | 11.5 | 123 |
| chosen by the replay | **7.0** | -1.3 [-1.6, -1.0] | 10.0 | – | 31 | -30 [-42, -19] | 7.8 | – |

**a lower level, a slack, a monitor or an age limit beside the threshold: failures and unused cycles** (`table_remedies.csv`)

| Rule | Same set: Fail (%) | Same set: Never | Same set: Unused | Other set, recorded mode: Fail (%) | Other set, recorded mode: Never | Other set, recorded mode: Unused | Other set, unrecorded mode: Fail (%) | Other set, unrecorded mode: Never | Other set, unrecorded mode: Unused |
|---|---|---|---|---|---|---|---|---|---|
| threshold alone | 9.2 [6.1, 12.2] | 0 | 4.9 | 10.3 [7.2, 13.7] | 0 | 5.0 | 98.6 [97.2, 99.8] | 79 | 97 |
| level of 5 percent | 5.3 [3.2, 7.8] | 0 | 6.2 | 3.4 [1.5, 5.6] | 0 | 6.3 | 98.6 [97.2, 99.8] | 78 | 97 |
| slack of 5 cycles | 1.6 [0.5, 3.0] | 0 | 9.3 | 0.9 [0.0, 2.2] | 0 | 9.4 | 98.3 [96.4, 99.8] | 76 | 99 |
| monitor | 8.6 [5.6, 11.7] | 0 | 7.1 | 10.1 [6.9, 13.5] | 0 | 6.2 | 0.0 [0.0, 2.5] | 0 | 145 |
| slack and monitor | 1.6 [0.5, 3.0] | 0 | 11.1 | 0.4 [0.0, 1.1] | 0 | 10.3 | 0.0 [0.0, 2.5] | 0 | 145 |
| threshold or age limit | 2.6 [1.2, 4.4] | 0 | 55.9 | 1.8 [0.5, 3.3] | 0 | 59.4 | 0.0 [0.0, 2.5] | 0 | 144 |
| age replacement | 8.8 [5.7, 12.1] | 0 | 59.5 | 8.1 [4.7, 12.2] | 0 | 63.4 | 0.0 [0.0, 2.5] | 0 | 144 |

**ten monitors on engines whose failure mode the records lack** (`table_check.csv`)

| Monitor | Fail (%) | Life at: call (%) | Needless calls (%): Same set | Needless calls (%): Other set | Extra unused: cycles |
|---|---|---|---|---|---|
| no monitor | 96.9 [95.1, 98.5] | – | – | – | – |
| scaled distance (ours) | **0.0 [0.0, 1.1]** | 48 | 5.1 | 3.7 | 4.6 |
| distance without scaling | 6.3 [4.1, 8.7] | 57 | 3.3 | 2.7 | 0.6 |
| Mahalanobis distance | 2.4 [1.3, 3.6] | 51 | 2.2 | 1.6 | 1.5 |
| residual chart | 4.5 [3.1, 6.0] | 55 | 3.2 | 1.8 | 2.6 |
| scaled distance, absolute | **0.0 [0.0, 1.1]** | 10 | 4.7 | 5.6 | – |
| without scaling, absolute | **0.0 [0.0, 1.1]** | 15 | 3.8 | 4.1 | 2.0 |
| isolation forest | 5.5 [3.7, 7.3] | 40 | 2.5 | 4.1 | – |
| spread of networks | 72.2 [68.9, 75.5] | 55 | 3.3 | 2.8 | 3.3 |
| age limit | 31.1 [26.5, 36.0] | 54 | – | – | 62.6 |

**when many records end before a failure: six ways to calibrate, failures in percent and unused cycles** (`table_running.csv`)

| Calibration |  | 42% running: Fail | 42% running: Unused |  | 60% running: Fail | 60% running: Unused |  | Old age rule: Fail | Old age rule: Unused |  | Old predictor: Fail | Old predictor: Unused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all lives known | – | 9.3 | 16 | – | 9.3 | 19 | – | 9.4 | 24 | – | 9.2 | 22 |
| failed alone | – | 8.3 | 17 | – | 7.7 | 21 | – | 8.9 | 26 | – | 8.0 | 23 |
| all, cautious score | – | 0.0 | 172 | – | 0.0 | 176 | – | 0.0 | 172 | – | 0.0 | 170 |
| early entrants | – | 8.4 | 25 | – | 5.3 | 49 | – | 0.6 | 68 | – | 0.7 | 49 |
| with age limit (ours) | – | 9.3 | 26 | – | 8.0 | 46 | – | 9.7 | 38 | – | 0.7 | 50 |
| after Raszka et al. | – | 11.6 | 25 | – | 9.1 | 43 | – | 9.2 | 38 | – | 0.9 | 55 |

**six forms of the calibration, with and without a proved bound** (`table_forms.csv`)

| Form of the calibration | Bound (%) | Fail (%) | Highest (%) | Unused |
|---|---|---|---|---|
| leave-one-out, main comparison | none | 9.6 | 12 | 8.3 |
| leave-one-out, rank for 95% confidence | none | 5.2 | 7 | 11.1 |
| leave-one-out with monitor | none | 9.1 | 12 | 12.7 |
| separate halves | 10 | 8.4 | 10 | 13.8 |
| halves with monitor, separate limits | 10 | 8.2 | 10 | 15.4 |
| halves with monitor, joint calibration | 10 | 8.2 | 10 | 15.4 |

**the newer simulator N-CMAPSS, five flights of notice: failures and unused flights** (`table_sealed.csv`)

| Rule | Recorded components: Fail (%) | Recorded components: Unused |  | Unrecorded component: Fail (%) | Unrecorded component: Never | Unrecorded component: Unused |
|---|---|---|---|---|---|---|
| threshold alone | 10.0 [5.9, 14.7] | 6.5 | – | 35.1 [24.3, 45.9] | 24 | 20 |
| monitor, scaled distance | 8.9 [5.0, 13.5] | 6.5 | – | 2.7 [0.0, 6.8] | 1 | 35 |
| monitor, without scaling | 9.7 [5.7, 14.3] | 6.4 | – | 5.4 [1.4, 10.8] | 1 | 18 |
| threshold or age limit | 2.3 [0.6, 4.6] | 20.1 | – | 0.0 [0.0, 4.9] | 0 | 21 |
| boosted trees | 9.9 [5.8, 14.7] | 7.2 | – | 36.5 [25.7, 47.3] | 35 | 10 |
| age replacement | 9.3 [4.3, 14.8] | 21.1 | – | 10.8 [4.1, 18.9] | 4 | 17 |

**error of the predictions on the test engines, long lives cut at 125 cycles** (`table_accuracy.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 10.2 | 10.1 | 10.6 | 11.8 |
| mean of the nearest states | 10.4 | 10.6 | 12.8 | 10.9 |
| machine average | 14.2 | 14.2 | 16.6 | 14.8 |
| boosted trees | 10.3 | 10.1 | 9.1 | 11.2 |
| networks | 10.2 | 9.8 | 10.5 | 11.1 |
| Qin et al. | 9.5 | 10.9 | 9.2 | 11.2 |
| Akbari Pour et al. | 10.8 | 11.6 | 10.8 | 12.4 |
| Zhang et al. | 10.3 | 16.2 | 10.2 | 18.7 |

**the same error against the true lives** (`tableS_accuracy.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 11.5 | 22.7 | 12.2 | 24.5 |
| mean of the nearest states | 11.6 | 22.8 | 14.3 | 23.6 |
| machine average | 15.6 | 27.5 | 17.9 | 27.3 |
| boosted trees | 11.5 | 22.3 | 10.8 | 23.9 |
| networks | 11.4 | 22.5 | 12.4 | 24.3 |
| smallest possible error | 3.7 | 18.3 | 4.7 | 19.5 |

**score of the challenge of 2008 on the same engines, lower is better** (`tableS_challenge.csv`)

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| local linear fit (plane) | 165 | 524 | 225 | 675 |
| mean of the nearest states | 171 | 677 | 1,227 | 597 |
| machine average | 274 | 747 | 1,433 | 973 |
| boosted trees | 150 | 602 | 193 | 635 |

**engines: unused cycles and failures at five lead times** (`tableS_engines.csv`)

| Set | Prediction or rule | Unused cycles at a lead time of: 10 | Unused cycles at a lead time of: 20 | Unused cycles at a lead time of: 30 | Unused cycles at a lead time of: 40 | Unused cycles at a lead time of: 50 | Unused cycles at a lead time of: 60 | Fails in service at a lead time of: 10 | Fails in service at a lead time of: 20 | Fails in service at a lead time of: 30 | Fails in service at a lead time of: 40 | Fails in service at a lead time of: 50 | Fails in service at a lead time of: 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | nearest states | 4.5 | 4.4 | 4.8 | 5.8 | 8.2 | 14.2 | 7.9 | 9.3 | 9.9 | 9.7 | 10.1 | 9.6 |
|  | local linear fit (plane) | 2.6 | 3.6 | 4.0 | 5.4 | 8.6 | 15.5 | 9.6 | 9.3 | 8.7 | 9.6 | 9.8 | 9.1 |
|  | mean of the nearest states | 5.0 | 4.8 | 5.1 | 5.9 | 8.4 | 14.2 | 7.9 | 9.5 | 10.8 | 10.1 | 9.9 | 9.9 |
|  | whole machines, learned distance | 4.2 | 4.7 | 5.1 | 5.8 | 8.4 | 15.6 | 8.3 | 8.1 | 9.9 | 8.9 | 10.3 | 11.5 |
|  | nearest states, plain distance | 12.0 | 16.8 | 21.7 | 29.0 | 38.9 | 47.5 | 10.8 | 8.4 | 10.3 | 10.1 | 8.7 | 9.6 |
|  | whole machines, plain distance | 10.9 | 16.6 | 21.9 | 31.1 | 38.8 | 47.7 | 8.5 | 10.4 | 9.3 | 10.0 | 8.9 | 8.8 |
|  | machine average | 6.7 | 10.9 | 14.9 | 20.1 | 30.6 | 48.6 | 8.5 | 10.4 | 11.2 | 9.2 | 9.7 | 9.6 |
|  | local linear fit, whole machines | 10.0 | 11.7 | 13.6 | 14.5 | 16.7 | 23.4 | 12.8 | 9.9 | 10.9 | 11.2 | 11.2 | 9.7 |
|  | boosted trees | 6.4 | 6.9 | 8.2 | 10.0 | 11.3 | 17.6 | 8.9 | 8.9 | 8.9 | 6.3 | 9.2 | 8.5 |
|  | age replacement | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 |
|  | score after Raszka et al. | 4.4 | 4.6 | 5.1 | 6.1 | 9.5 | 16.7 | 7.8 | 8.9 | 8.7 | 9.5 | 11.3 | 10.1 |
|  | lower bound after Yeh and Yao | 3.6 | 3.9 | 4.5 | 6.5 | 11.6 | 18.0 | 12.3 | 12.3 | 10.8 | 8.1 | 8.0 | 8.7 |
| FD002 | nearest states | 3.7 | 4.3 | 6.1 | 9.0 | 13.9 | 19.6 | 8.4 | 9.9 | 9.6 | 9.4 | 9.8 | 9.7 |
|  | local linear fit (plane) | 3.3 | 4.1 | 5.8 | 8.9 | 14.0 | 20.2 | 8.7 | 10.3 | 9.6 | 9.5 | 9.8 | 9.5 |
|  | mean of the nearest states | 5.1 | 5.3 | 7.1 | 8.7 | 12.9 | 18.1 | 9.2 | 8.7 | 9.5 | 10.5 | 9.9 | 9.3 |
|  | whole machines, learned distance | 4.6 | 4.9 | 6.8 | 8.8 | 13.9 | 19.3 | 9.6 | 9.9 | 9.3 | 10.7 | 10.0 | 8.6 |
|  | nearest states, plain distance | 8.9 | 11.7 | 18.2 | 26.3 | 38.8 | 47.5 | 10.8 | 10.2 | 9.2 | 9.2 | 8.5 | 9.1 |
|  | whole machines, plain distance | 8.8 | 12.5 | 19.2 | 27.4 | 39.9 | 47.8 | 10.1 | 9.4 | 9.2 | 9.5 | 8.5 | 9.3 |
|  | machine average | 6.5 | 10.2 | 16.2 | 25.7 | 38.6 | 50.8 | 10.8 | 10.8 | 9.5 | 8.1 | 9.0 | 9.5 |
|  | local linear fit, whole machines | 6.8 | 8.2 | 11.6 | 13.1 | 17.0 | 21.4 | 8.5 | 9.1 | 8.8 | 9.3 | 9.8 | 10.2 |
|  | boosted trees | 4.9 | 5.2 | 7.2 | 9.1 | 12.5 | 15.8 | 8.9 | 10.2 | 8.8 | 9.3 | 9.8 | 9.6 |
|  | age replacement | 60.6 | 60.6 | 60.6 | 60.6 | 60.6 | 60.6 | 8.9 | 8.9 | 8.9 | 8.9 | 8.9 | 8.9 |
|  | score after Raszka et al. | 3.6 | 4.4 | 5.8 | 8.6 | 14.3 | 18.7 | 8.7 | 9.7 | 10.4 | 9.5 | 9.1 | 9.5 |
|  | lower bound after Yeh and Yao | 3.3 | 4.4 | 6.3 | 8.9 | 13.6 | 17.1 | 10.8 | 9.7 | 8.2 | 8.2 | 9.9 | 10.6 |
| FD003 | nearest states | 5.8 | 7.7 | 9.3 | 12.2 | 16.5 | 22.5 | 8.1 | 7.9 | 9.4 | 10.4 | 10.8 | 11.8 |
|  | local linear fit (plane) | 6.1 | 8.1 | 9.4 | 11.7 | 15.4 | 21.2 | 8.3 | 7.3 | 9.6 | 9.9 | 10.2 | 11.0 |
|  | mean of the nearest states | 5.0 | 6.8 | 9.6 | 14.1 | 18.6 | 24.9 | 8.2 | 9.9 | 9.7 | 10.3 | 11.5 | 12.6 |
|  | whole machines, learned distance | 4.6 | 6.6 | 8.7 | 13.9 | 19.4 | 25.3 | 9.1 | 10.7 | 12.3 | 12.1 | 12.5 | 13.6 |
|  | nearest states, plain distance | 12.3 | 16.9 | 20.8 | 26.5 | 34.6 | 44.8 | 9.6 | 8.9 | 12.0 | 11.7 | 12.4 | 11.6 |
|  | whole machines, plain distance | 11.2 | 15.8 | 21.2 | 26.7 | 33.4 | 44.6 | 9.2 | 10.0 | 9.6 | 10.0 | 10.9 | 11.6 |
|  | machine average | 8.0 | 12.0 | 17.1 | 22.5 | 34.4 | 45.7 | 8.3 | 9.5 | 10.4 | 9.2 | 8.9 | 10.7 |
|  | local linear fit, whole machines | 22.6 | 24.4 | 30.5 | 34.4 | 38.8 | 45.7 | 6.8 | 6.7 | 8.1 | 8.8 | 8.5 | 8.1 |
|  | boosted trees | 7.5 | 8.7 | 10.5 | 12.0 | 14.2 | 18.5 | 9.9 | 7.1 | 5.5 | 6.1 | 9.9 | 10.1 |
|  | age replacement | 91.8 | 91.8 | 91.8 | 91.8 | 91.8 | 91.8 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 | 9.4 |
|  | score after Raszka et al. | 5.9 | 8.7 | 11.3 | 15.0 | 18.0 | 25.4 | 8.1 | 7.5 | 8.3 | 9.7 | 10.3 | 11.1 |
|  | lower bound after Yeh and Yao | 6.6 | 7.9 | 9.4 | 11.4 | 14.2 | 17.3 | 5.8 | 8.1 | 10.5 | 15.1 | 18.2 | 22.3 |
| FD004 | nearest states | 11.4 | 11.5 | 12.8 | 15.6 | 18.2 | 24.0 | 9.4 | 9.7 | 9.5 | 10.1 | 10.4 | 9.9 |
|  | local linear fit (plane) | 11.9 | 11.9 | 13.2 | 15.9 | 18.5 | 24.3 | 9.1 | 9.4 | 8.6 | 9.9 | 9.8 | 9.5 |
|  | mean of the nearest states | 9.4 | 9.7 | 11.4 | 14.6 | 17.9 | 23.9 | 9.4 | 9.9 | 9.6 | 10.6 | 11.6 | 11.6 |
|  | whole machines, learned distance | 9.9 | 9.8 | 11.8 | 14.7 | 19.4 | 26.6 | 10.8 | 12.6 | 11.2 | 11.7 | 11.2 | 10.2 |
|  | nearest states, plain distance | 13.4 | 17.1 | 22.6 | 29.2 | 35.9 | 44.8 | 11.6 | 11.0 | 10.1 | 9.1 | 9.5 | 9.4 |
|  | whole machines, plain distance | 14.2 | 17.4 | 23.3 | 29.2 | 36.4 | 46.7 | 11.4 | 10.5 | 9.0 | 9.2 | 10.1 | 8.7 |
|  | machine average | 12.1 | 15.6 | 19.9 | 26.5 | 37.5 | 47.2 | 11.6 | 11.6 | 11.1 | 11.4 | 9.8 | 9.5 |
|  | local linear fit, whole machines | 16.8 | 17.6 | 19.7 | 22.9 | 28.1 | 34.3 | 8.8 | 7.9 | 9.0 | 7.8 | 8.7 | 8.4 |
|  | boosted trees | 10.8 | 11.3 | 12.1 | 14.3 | 16.7 | 21.5 | 9.6 | 8.9 | 7.9 | 10.2 | 9.8 | 9.7 |
|  | age replacement | 90.4 | 90.4 | 90.4 | 90.4 | 90.4 | 90.4 | 9.9 | 9.9 | 9.9 | 9.9 | 9.9 | 9.9 |
|  | score after Raszka et al. | 10.7 | 10.8 | 11.9 | 14.9 | 17.9 | 24.1 | 8.5 | 10.4 | 9.2 | 9.8 | 10.5 | 10.0 |
|  | lower bound after Yeh and Yao | 10.5 | 11.0 | 12.1 | 13.8 | 16.1 | 19.2 | 9.9 | 9.2 | 8.4 | 11.7 | 14.1 | 18.5 |

**battery cells: unused cycles and failures at four lead times** (`tableS_cells.csv`)

| Set | Prediction or rule | Unused cycles: 2.5% | Unused cycles: 5% | Unused cycles: 10% | Unused cycles: 20% | Fails in service: 2.5% | Fails in service: 5% | Fails in service: 10% | Fails in service: 20% |
|---|---|---|---|---|---|---|---|---|---|
| MATR | nearest states | 56 | 77 | 92 | 154 | 5.0 | 7.4 | 8.9 | 6.0 |
|  | local linear fit (plane) | 59 | 73 | 91 | 166 | 7.3 | 11.3 | 12.6 | 9.6 |
|  | mean of the nearest states | 38 | 53 | 67 | 153 | 3.8 | 7.0 | 6.4 | 6.6 |
|  | whole machines, learned distance | 26 | 44 | 60 | 147 | 5.3 | 8.6 | 8.5 | 9.5 |
|  | nearest states, plain distance | 42 | 54 | 78 | 152 | 3.7 | 9.3 | 10.1 | 6.8 |
|  | whole machines, plain distance | 25 | 44 | 68 | 138 | 5.3 | 10.8 | 9.4 | 9.4 |
|  | machine average | 30 | 45 | 64 | 142 | 4.5 | 6.1 | 8.1 | 9.2 |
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
|  | machine average | 63 | 82 | 95 | 130 | 6.1 | 4.8 | 5.1 | 4.8 |
|  | local linear fit, whole machines | 166 | 131 | 113 | 107 | 1.9 | 1.6 | 3.9 | 3.9 |
|  | boosted trees | 47 | 38 | 47 | 61 | 9.6 | 3.5 | 2.9 | 5.8 |
|  | age replacement | 483 | 483 | 483 | 483 | 6.7 | 6.7 | 6.7 | 6.7 |
|  | score after Raszka et al. | 79 | 67 | 66 | 163 | 8.7 | 6.4 | 8.0 | 9.6 |
|  | lower bound after Yeh and Yao | 47 | 62 | 62 | 77 | 12.2 | 7.7 | 8.0 | 20.2 |

**trained networks and trees on the same halves of the engines: test error and unused cycles** (`tableS_trained.csv`)

| Predictor | Test error | Lead time 10 cycles: Unused | Lead time 10 cycles: Difference | Lead time 30 cycles: Unused | Lead time 30 cycles: Difference |
|---|---|---|---|---|---|
| local linear fit (plane) | 10.7 | 6.1 | -0.3 [-0.4, -0.1] | 8.5 | 0.1 [-0.1, 0.2] |
| mean of the nearest states | 11.2 | 5.9 | -0.6 [-0.8, -0.3] | **8.3** | -0.1 [-0.3, 0.2] |
| nearest states | 11.3 | 6.4 | – | 8.4 | – |
| multilayer perceptron | 11.4 | 7.3 | 0.8 [0.6, 1.1] | 8.9 | 0.5 [0.1, 0.8] |
| convolutional network | 11.4 | 7.9 | 1.5 [1.2, 1.8] | 10.7 | 2.3 [1.8, 2.7] |
| Dual-Mixer | 11.6 | 8.8 | 2.3 [2.0, 2.7] | 9.9 | 1.5 [1.2, 1.9] |
| boosted trees (LightGBM) | 11.6 | 5.8 | -0.6 [-0.9, -0.3] | 8.8 | 0.4 [0.0, 0.8] |
| LSTM | 12.0 | 5.9 | -0.6 [-0.9, -0.3] | 13.0 | 4.6 [4.1, 5.3] |
| CNN-LSTM | 12.1 | **5.7** | -0.8 [-1.0, -0.5] | 10.0 | 1.6 [1.2, 2.0] |
| transformer encoder | 12.3 | 8.6 | 2.2 [1.9, 2.5] | 11.8 | 3.4 [2.9, 4.0] |
| TCN | 12.6 | 8.5 | 2.1 [1.7, 2.4] | 11.9 | 3.5 [3.1, 4.0] |
| machine average | 14.9 | 8.2 | 1.8 [1.4, 2.2] | 17.4 | 9.0 [8.1, 9.9] |
| ridge regression | 15.5 | 9.1 | 2.7 [2.3, 3.1] | 12.6 | 4.2 [3.6, 4.8] |

**a failure mode that the records lack: the threshold alone, case by case** (`tableS_unknown.csv`)

| Case | Prediction | Fail (%) | Never (%) | Unused |
|---|---|---|---|---|
| FD001 to FD003 | nearest states | 100.0 | 100.0 | – |
|  | local linear fit (plane) | 100.0 | 100.0 | – |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | machine average | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 70.9 | 67.7 | 106.8 |
|  | boosted trees | 100.0 | 100.0 | – |
|  | age replacement | 0.0 | 0.0 | 149.8 |
| FD002 to FD004 | nearest states | 98.0 | 70.2 | 96.7 |
|  | local linear fit (plane) | 98.0 | 70.2 | 96.7 |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | machine average | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 79.2 | 69.1 | 47.1 |
|  | boosted trees | 97.6 | 72.7 | 90.3 |
|  | age replacement | 0.0 | 0.0 | 141.9 |
| FD003: first mode recorded, second new | nearest states | 100.0 | 100.0 | – |
|  | local linear fit (plane) | 100.0 | 100.0 | – |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | machine average | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 64.8 | 57.2 | 95.2 |
|  | boosted trees | 100.0 | 97.0 | – |
|  | age replacement | 0.0 | 0.0 | 148.2 |
| FD003: second mode recorded, first new | nearest states | 100.0 | 99.7 | – |
|  | local linear fit (plane) | 100.0 | 99.4 | – |
|  | mean of the nearest states | 100.0 | 99.7 | – |
|  | machine average | 100.0 | 79.8 | – |
|  | whole machines, learned distance | 100.0 | 98.8 | – |
|  | local linear fit, whole machines | 100.0 | 96.1 | – |
|  | boosted trees | 100.0 | 100.0 | – |
|  | age replacement | 61.9 | 23.4 | 44.0 |
| FD004: first mode recorded, second new | nearest states | 99.7 | 96.7 | 88.7 |
|  | local linear fit (plane) | 99.4 | 93.3 | 116.5 |
|  | mean of the nearest states | 100.0 | 100.0 | – |
|  | machine average | 100.0 | 100.0 | – |
|  | whole machines, learned distance | 100.0 | 100.0 | – |
|  | local linear fit, whole machines | 86.5 | 75.5 | 57.8 |
|  | boosted trees | 97.0 | 59.2 | 93.4 |
|  | age replacement | 0.0 | 0.0 | 141.0 |
| FD004: second mode recorded, first new | nearest states | 93.0 | 71.6 | 6.3 |
|  | local linear fit (plane) | 92.0 | 71.0 | 10.7 |
|  | mean of the nearest states | 93.7 | 72.4 | 5.8 |
|  | machine average | 77.6 | 54.5 | 12.4 |
|  | whole machines, learned distance | 93.5 | 71.5 | 5.3 |
|  | local linear fit, whole machines | 86.3 | 64.5 | 13.8 |
|  | boosted trees | 91.5 | 69.2 | 8.1 |
|  | age replacement | 51.0 | 21.8 | 53.3 |

**a failure mode that the records lack: every monitor, case by case** (`tableS_monitors.csv`)

| Case | Monitor | Fail (%) | Life at call (%) | Unused | Needless (%) |
|---|---|---|---|---|---|
| FD001 to FD003 | scaled distance | 0.0 | 35 | 173.5 | 6.0 |
|  | distance without scaling | 0.0 | 41 | 155.4 | 5.0 |
|  | scaled distance, absolute | 0.0 | 8 | 252.2 | 6.5 |
|  | distance without scaling, absolute | 0.0 | 11 | 242.0 | 1.5 |
|  | Mahalanobis distance | 0.0 | 36 | 169.2 | 2.5 |
|  | residual chart | 0.0 | 43 | 148.3 | 2.0 |
|  | isolation forest | 0.0 | 15 | 232.7 | 1.0 |
|  | age limit instead of a monitor | 0.0 | 45 | 149.8 | – |
| FD002 to FD004 | scaled distance | 0.0 | 46 | 132.0 | 3.6 |
|  | distance without scaling | 0.0 | 52 | 112.8 | 2.5 |
|  | scaled distance, absolute | 0.0 | 9 | 239.0 | 4.6 |
|  | distance without scaling, absolute | 0.0 | 9 | 239.9 | 4.6 |
|  | Mahalanobis distance | 0.0 | 47 | 129.5 | 2.3 |
|  | residual chart | 0.0 | 47 | 128.6 | 3.6 |
|  | isolation forest | 0.2 | 15 | 222.1 | 3.1 |
|  | age limit instead of a monitor | 0.0 | 44 | 141.9 | – |
| FD003: first mode recorded, second new | scaled distance | 0.0 | 31 | 186.3 | 6.1 |
|  | distance without scaling | 0.0 | 45 | 141.9 | 2.3 |
|  | scaled distance, absolute | 0.0 | 8 | 252.6 | 6.8 |
|  | distance without scaling, absolute | 0.0 | 17 | 223.4 | 4.5 |
|  | Mahalanobis distance | 0.0 | 33 | 178.3 | 2.3 |
|  | residual chart | 0.0 | 32 | 181.2 | 3.0 |
|  | isolation forest | 0.0 | 20 | 218.9 | 4.5 |
|  | age limit instead of a monitor | 0.0 | 45 | 148.2 | – |
| FD003: second mode recorded, first new | scaled distance | 0.0 | 61 | 50.7 | 4.6 |
|  | distance without scaling | 39.4 | 78 | 18.1 | 1.9 |
|  | scaled distance, absolute | 0.0 | 12 | 149.1 | 3.7 |
|  | distance without scaling, absolute | 0.0 | 31 | 107.8 | 2.8 |
|  | Mahalanobis distance | 15.0 | 72 | 29.7 | 3.7 |
|  | residual chart | 21.1 | 72 | 29.3 | 1.9 |
|  | isolation forest | 10.4 | 53 | 62.9 | 0.0 |
|  | age limit instead of a monitor | 61.9 | 71 | 44.0 | – |
| FD004: first mode recorded, second new | scaled distance | 0.0 | 46 | 130.3 | 6.0 |
|  | distance without scaling | 0.0 | 55 | 105.5 | 0.3 |
|  | scaled distance, absolute | 0.0 | 10 | 236.6 | 6.0 |
|  | distance without scaling, absolute | 0.0 | 10 | 236.3 | 4.3 |
|  | Mahalanobis distance | 0.0 | 47 | 128.7 | 2.0 |
|  | residual chart | 0.0 | 48 | 127.4 | 5.3 |
|  | isolation forest | 1.0 | 24 | 193.4 | 2.0 |
|  | age limit instead of a monitor | 0.0 | 44 | 141.0 | – |
| FD004: second mode recorded, first new | scaled distance | 0.0 | 50 | 79.4 | 3.5 |
|  | distance without scaling | 0.0 | 58 | 61.7 | 0.5 |
|  | scaled distance, absolute | 0.0 | 10 | 162.5 | 4.0 |
|  | distance without scaling, absolute | 0.0 | 11 | 160.7 | 0.5 |
|  | Mahalanobis distance | 0.0 | 52 | 74.3 | 0.5 |
|  | residual chart | 2.6 | 63 | 51.4 | 2.0 |
|  | isolation forest | 8.2 | 54 | 67.8 | 2.0 |
|  | age limit instead of a monitor | 49.9 | 69 | 52.3 | – |

**after the first records of a new mode: share of its engines that still fail, percent** (`tableS_first.csv`)

| Prediction or rule | Records of the new mode: 0 | Records of the new mode: 1† | Records of the new mode: 2 | Records of the new mode: 5 | Records of the new mode: 10 | Records of the new mode: 20 |
|---|---|---|---|---|---|---|
| nearest states | 98.2 | 49.5 | 67.3 | 45.5 | 29.8 | 22.4 |
| local linear fit (plane) | 97.9 | 48.1 | 50.7 | 40.0 | 31.6 | 20.9 |
| mean of the nearest states | 98.4 | 68.8 | 76.6 | 55.1 | 39.0 | 23.8 |
| machine average | 94.4 | 74.6 | 52.5 | 26.7 | 19.1 | 15.1 |
| whole machines, learned distance | 98.4 | 96.5 | 66.6 | 45.2 | 29.2 | 19.1 |
| local linear fit, whole machines | 84.4 | 10.3 | 29.1 | 10.8 | 12.2 | 13.6 |
| boosted trees | 97.1 | 35.6 | 38.5 | 21.3 | 13.0 | 13.9 |
| nearest states with monitor, separate limits | 0.0 | 6.4 | 17.9 | 25.0 | 22.7 | 19.4 |
| nearest states with monitor, joint calibration | 0.0 | 6.4 | 17.9 | 25.9 | 23.9 | 20.4 |
| the same without scaling, separate limits | 9.9 | 13.2 | 26.7 | 34.6 | 26.9 | 21.2 |
| the same without scaling, joint calibration | 9.9 | 13.2 | 26.8 | 35.0 | 27.8 | 21.2 |

**fleets in which few engines have a second mode: unused cycles, failures of all, failures of the few** (`tableS_rare_wide.csv`)

| Prediction | FD001+FD003, 5%: Unused | FD001+FD003, 5%: All | FD001+FD003, 5%: Rare | FD001+FD003, 10%: Unused | FD001+FD003, 10%: All | FD001+FD003, 10%: Rare | FD001+FD003, 20%: Unused | FD001+FD003, 20%: All | FD001+FD003, 20%: Rare | FD002+FD004, 5%: Unused | FD002+FD004, 5%: All | FD002+FD004, 5%: Rare | FD002+FD004, 10%: Unused | FD002+FD004, 10%: All | FD002+FD004, 10%: Rare |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nearest states | 4.4 | 11.3 | 53.3 | 5.8 | 8.4 | 44.4 | 6.0 | 8.8 | 23.6 | 6.5 | 10.1 | 43.6 | 7.5 | 10.0 | 45.1 |
| local linear fit (plane) | 4.4 | 11.3 | 56.7 | 5.7 | 7.9 | 37.8 | 6.2 | 9.6 | 32.3 | 6.5 | 9.7 | 40.9 | 7.4 | 9.6 | 46.4 |
| mean of the nearest states | 5.5 | 7.3 | 53.3 | 6.7 | 8.7 | 44.4 | 6.3 | 9.8 | 22.1 | 7.5 | 10.1 | 65.5 | 7.8 | 10.3 | 39.2 |
| machine average | 14.4 | 8.9 | 33.3 | 14.8 | 6.5 | 4.5 | 12.4 | 11.2 | 5.4 | 14.7 | 7.9 | 16.1 | 15.4 | 9.1 | 29.7 |
| whole machines, learned distance | 6.2 | 6.5 | 55.6 | 6.7 | 8.1 | 9.1 | 5.8 | 11.2 | 10.7 | 7.8 | 9.8 | 35.5 | 7.8 | 9.1 | 36.5 |
| boosted trees | 7.0 | 4.5 | 0.0 | 7.8 | 6.1 | 4.5 | 8.2 | 7.1 | 16.1 | 7.8 | 8.8 | 19.4 | 8.7 | 7.3 | 29.7 |

**records that end before a failure: every set and every way to calibrate** (`tableS_running_wide.csv`)

| Set | Calibration | Early end: Running | Early end: Fail | Early end: Unused | Very early end: Running | Very early end: Fail | Very early end: Unused | Old age rule: Running | Old age rule: Fail | Old age rule: Unused | Old predictor: Running | Old predictor: Fail | Old predictor: Unused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | all lives known | 41 | 9.1 | 7 | 59 | 9.1 | 9 | 54 | 10.5 | 9 | 70 | 10.1 | 8 |
|  | all, cautious score | – | 0.0 | 152 | – | 0.0 | 154 | – | 0.0 | 152 | – | 0.0 | 152 |
|  | early entrants, age limit | – | 10.0 | 22 | – | 5.4 | 57 | – | 11.1 | 25 | – | 0.0 | 44 |
|  | after Raszka et al. | – | 7.8 | 19 | – | 9.3 | 55 | – | 9.8 | 22 | – | 0.5 | 47 |
|  | failed alone | – | 8.6 | 7 | – | 7.9 | 11 | – | 9.6 | 9 | – | 10.9 | 9 |
| FD002 | all lives known | 41 | 9.2 | 9 | 59 | 9.4 | 11 | 57 | 9.4 | 12 | 72 | 8.8 | 11 |
|  | all, cautious score | – | 0.0 | 154 | – | 0.0 | 157 | – | 0.0 | 154 | – | 0.0 | 154 |
|  | early entrants, age limit | – | 9.2 | 10 | – | 9.2 | 13 | – | 10.9 | 21 | – | 0.1 | 37 |
|  | after Raszka et al. | – | 14.0 | 7 | – | 9.8 | 12 | – | 11.1 | 19 | – | 0.0 | 50 |
|  | failed alone | – | 8.3 | 10 | – | 9.0 | 12 | – | 11.6 | 11 | – | 7.0 | 13 |
| FD003 | all lives known | 45 | 7.3 | 28 | 62 | 7.9 | 36 | 60 | 7.3 | 50 | 71 | 6.6 | 50 |
|  | all, cautious score | – | 0.0 | 194 | – | 0.0 | 198 | – | 0.0 | 196 | – | 0.1 | 192 |
|  | early entrants, age limit | – | 8.7 | 54 | – | 5.4 | 87 | – | 9.4 | 65 | – | 2.6 | 80 |
|  | after Raszka et al. | – | 6.3 | 57 | – | 4.0 | 82 | – | 6.1 | 68 | – | 2.8 | 82 |
|  | failed alone | – | 6.1 | 31 | – | 5.9 | 39 | – | 4.9 | 54 | – | 8.0 | 48 |
| FD004 | all lives known | 43 | 10.3 | 18 | 60 | 9.8 | 21 | 60 | 9.8 | 26 | 72 | 10.2 | 20 |
|  | all, cautious score | – | 0.0 | 186 | – | 0.0 | 196 | – | 0.0 | 185 | – | 0.0 | 184 |
|  | early entrants, age limit | – | 9.5 | 19 | – | 8.8 | 27 | – | 8.0 | 41 | – | 1.0 | 38 |
|  | after Raszka et al. | – | 12.7 | 18 | – | 10.3 | 24 | – | 8.1 | 44 | – | 1.2 | 40 |
|  | failed alone | – | 8.9 | 20 | – | 7.0 | 23 | – | 7.2 | 29 | – | 8.3 | 23 |
| MATR | all lives known | 42 | 8.4 | 204 | 58 | 9.5 | 228 | 60 | 8.1 | 225 | 71 | 8.1 | 264 |
|  | all, cautious score | – | 0.0 | 596 | – | 0.0 | 669 | – | 0.0 | 618 | – | 0.0 | 614 |
|  | early entrants, age limit | – | 3.0 | 467 | – | 1.2 | 556 | – | 3.1 | 466 | – | 1.3 | 478 |
|  | failed alone | – | 6.8 | 222 | – | 9.4 | 245 | – | 5.9 | 235 | – | 7.5 | 258 |
| HUST | all lives known | 40 | 4.7 | 392 | 58 | 4.5 | 486 | 56 | 4.0 | 404 | 40 | 4.7 | 392 |
|  | all, cautious score | – | 0.0 | 1,456 | – | 0.0 | 1,547 | – | 0.0 | 1,478 | – | 0.0 | 1,456 |
|  | failed alone | – | 6.4 | 383 | – | 13.7 | 287 | – | 2.9 | 370 | – | 6.4 | 383 |

**what we expected of rule and predictors on the C-MAPSS engines and the battery cells, and what came** (`tableS_statements.csv`)

| Statement | Outcome | Held |
|---|---|---|
| Leave-one-out calibration lets at most two points more fail than promised, pooled over the engines and over the cells | 4.4, 9.6, and 19.4 percent of the engines and 4.4, 8.7, and 18.9 percent of the cells at promised 5, 10, and 20 | yes |
| Long lead times: more unused life with the average of similar machines than with the mean of the nearest states, five sets of six or more | on 5 sets | yes |
| At long lead times the learned distance leaves less unused life than the plain one on at least five of the six sets, for whole machines and for nearest states | on 5 and 5 sets | yes |
| With the learned distance, whole machines and nearest states leave the same unused life within 20 percent | 3 percent less with whole machines | yes |
| Cost: nearest states not above the average of similar machines, nor above age replacement | cheaper on both sets of cells: the average of similar machines | no |
| The error scale of Raszka et al. changes the unused life by less than 15 percent on average | 11 percent more unused life | yes |
| A lower bound calibrated over all cycles, after Yeh and Yao, lets the share of failures differ by five points or more between lead times on at least three of the four engine sets | on 2 of 4 sets | no |
| The closed form of Eq. (5) is within 30 percent or 2 cycles (cells 10) of the measured unused life in at least 85 percent of the settings | in 398 of 480 settings, between this bound and that for a failure, 70 percent | undecided |
| Averaged over the divisions, the replay is as close in at least 85 percent of the engine settings (found on the cells, tested on the engines) | in 648 of 648 | yes |
| The predictor chosen by the replay leaves at most 10 percent or 1 cycle more than the best one in at least 19 of 24 engine cases (found on the cells, tested on the engines) | in 24 of 24 | yes |
| In a single division the replay is as close in at least 80 percent of the engine cases | in 91 percent of 5,832 | yes |
| With the monitor in the joint calibration at most 12 percent fail at a promised 10 | 9.5 percent of the engines and 8.1 percent of the cells, distance without scaling | yes |
| Cells with uncut lives, both sets: lower error over life with the plane or the mean than with the average of similar machines, with a line through the loss of capacity, with the age, and with the charging protocol alone | cycles on HUST: 147, the others 154 or more; on MATR: 363, average of similar machines 259, protocol 322 | no |
| In the last 5 percent of life the mean of 1,000 states is too high on all six sets, and higher than the plane | 4 to 29 cycles too high; the plane from 4 too low to 3 too high (cells with uncut lives) | yes |
| The size in the proposition on averages at the failure is right within a factor of 0.5 to 1.5, mean of the sets | the error is 0.46 times the predicted one | no |

**what we expected of monitors, of records without a failure and of the rest, and what came** (`tableS_statements.csv`)

| Block | Statement | Outcome | Held |
|---|---|---|---|
| Unrecorded and rare modes | Without a monitor at least a third of the engines with an unrecorded mode fail at a promised 10 percent | 96.9 percent | yes |
|  | The distance without scaling halves the failures in at least five of six cases | in 6 cases | yes |
|  | It misses no more of these engines than the Mahalanobis distance, the residual chart, and the isolation forest; we had expected it to be the best monitor | 6.3 percent against 2.4, 4.5, and 5.5 | no |
|  | In another set with the recorded mode the predictor with the smaller reserve loses more engines, and at least 80 percent of them are late calls | all of them are late calls; the order holds in 2 of 2 transfers | yes |
|  | A slack of five cycles halves these late calls and changes nothing for the unrecorded mode, and the monitor does the reverse | in 2 of 2 transfers | yes |
|  | Five records of the new mode halve its failures | from 98 to 46 percent with the nearest states | yes |
|  | With 5 or 10 percent of a rare second mode the plane leaves at least 20 percent less unused life than the mean | 20, 15, 14, and 4 percent less in four fleets, in the first of them with more failures | in one |
|  | With uncut lives at least 80 percent of the engines with an unrecorded mode still fail, and more life stays unused where the mode is recorded (written down after all other runs) | 95.8 percent; 10.7 instead of 8.1 cycles | yes |
| Records without a failure | Cautious score and age limit keep the share of failures within two points of the promised level in every set and scenario | up to 22.7 percent at a promised 20 | no |
|  | With half of the machines still running the age limit leaves less unused life than the cautious score | in 42 of 78 settings | no |
|  | A threshold from the failed machines alone lets at least three points more fail than promised in one scenario | 26 percent at a promised 5 | yes |
|  | The threshold after Raszka et al. lets at most 12 percent fail after the old age rule and leaves 0.8 to 1.25 times our unused life | 9.2 percent, 1.01 times | yes |
| Separate halves with the monitor | Calibrated together, they let at most 12 percent fail at a promised 10 | 8.2 percent | yes |
|  | In the five cases with at least 19 calibrating engines at most 5 percent of the engines with an unrecorded mode fail | none; 99 percent in the sixth case, with 18 engines and no limit | yes |

**what we expected of N-CMAPSS and the home batteries, and what came** (`tableS_statements_2.csv`)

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

**N-CMAPSS file by file: failing components, and failures with and without the monitor, percent** (`tableS_files.csv`)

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

**N-CMAPSS: every rule at five and at ten flights of notice** (`tableS_sealed.csv`)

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

**home batteries in the field: every rule at 28 and at 56 days of notice** (`tableS_bboxx.csv`)

| Rule | 28 days, 10 percent: Fail | 28 days, 10 percent: Unused | 28 days, 20 percent: Fail | 28 days, 20 percent: Unused | 56 days, 10 percent: Fail | 56 days, 10 percent: Unused | 56 days, 20 percent: Fail | 56 days, 20 percent: Unused |
|---|---|---|---|---|---|---|---|---|
| nearest states, early entrants, age limit | 8.9 | 74.7 | 25.7 | 58.6 | 7.4 | 77.2 | 23.6 | 63.8 |
| the same, library of repaired batteries alone | 12.3 | 69.1 | 22.0 | 57.9 | 9.5 | 74.2 | 18.5 | 65.7 |
| the same, with separate halves | 12.5 | 71.8 | 20.7 | 65.4 | 10.2 | 75.2 | 17.6 | 70.2 |
| nearest states, all batteries, cautious score | 0.6 | 98.6 | 2.2 | 88.9 | 0.0 | 96.2 | 1.0 | 89.3 |
| nearest states, threshold from repaired batteries alone | 5.3 | 80.1 | 11.9 | 70.1 | 5.4 | 78.9 | 11.7 | 70.9 |
| boosted trees, early entrants, age limit | 15.4 | 63.2 | 23.1 | 54.2 | 10.0 | 71.4 | 19.4 | 61.3 |
| age replacement | 9.7 | 95.0 | 19.8 | 79.8 | 10.0 | 81.3 | 19.4 | 72.7 |

**our runs with their minutes and processors** (`tableS_runs.csv`)

| Run | Content | Minutes | Processor |
|---|---|---|---|
| 23c | rule on the engine sets, all predictors, 30 divisions | 17 | AMD EPYC 7B12 |
| 25c | unknown failure modes, 10 to 12 divisions | 12 | AMD EPYC 7B12 |
| 25d | first failures and rare modes, 10 divisions | 31 | AMD EPYC 7B12 |
| 24b | machines still running, 40 divisions | 24 | AMD EPYC 7B12 |
| 23d | rule on the cells with uncut lives, 30 divisions | 13 | AMD EPYC 7B12 |
| 22d | test engines with three cuts; averages near the failure | 5 | AMD EPYC 7B12 |
| 22c | accuracy over the life of the cells | 12 | AMD EPYC 7B12 |
| S1 | rule on the engine sets, choice by the replay; test engines | 16 | AMD EPYC 7B12 |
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
| S12 | predictors of the article on the halves of the trained models | 4 | Intel Xeon, 2.20 GHz |
