# Changes after PLAN.md was hashed
1. 2026-12-24T00:03:20Z. Cause: the random draw of five configurations gave cnnlstm and transformer only windows of 30 cycles, while for every other model a
   window of 50 was 0.4 to 3 cycles better in cross-validation on training machines. Change: a sweep for all nine models, windows of 30, 50 and 80 cycles
   with the best configuration of the first round (3 more configurations each, same two folds); the best of all eight is used. The check with 2.5 times
   the passes is repeated for the configurations chosen now. The main stage had run for about 4 minutes; its files are kept apart and not used, and no test
   prediction had been scored.
2. Same time. Order of the main stage: all five seeds with age first, then the variant without age, so that a stopped run keeps the primary results.
3. 2026-12-24T01:15:55Z. Speed only: the convolutions of cnn use another memory layout (same mathematics, rounding differs). In the variant without age the two
   slowest networks (cnn, dualmixer) come last. Expected total time of the main stage about 20 hours on 2 cores, so the limit is set to 20 hours instead of 14;
   seeds of the variant without age that are not finished then are reported as missing. Decided before any test prediction was scored.
4. 2026-12-24T01:21:44Z. An independent review of the code (before any scoring) found two files of the stopped main stage that worker processes had still written after the
   others were set aside (final, FD003, cnn and dualmixer, seed 0; the cnn had the old configuration). Both were set aside too and are trained again. evaluate.py and
   pack.py now stop when a file's configuration or number of passes differs from CHOSEN.json.
5. Same review, evaluation only, decided before any scoring: (a) the bootstrap of waste and M recomputes the thresholds in every draw (fixed thresholds gave intervals
   that were too narrow); (b) the rule by age alone is judged on the same halves as the models; (c) incomplete halvings are skipped. tests/test_nets.py got tests for
   the N-CMAPSS reader and for the new bootstrap.
6. Correction of the plan's wording: "seed fixed" in the search means a fixed seed per configuration and fold, not one seed for all configurations.
7. 2026-12-24T16:31:39Z, before any scoring. A lead time of 30 cycles is added to the tables, because the manuscript now uses it as its main setting. The planned lead
   times (5, 10, 20) and the planned primary setting (10 cycles, 10 %) stay as they are.
8. 2026-12-24T21:16:38Z, before any scoring. At the limit of 20 hours 5 of 2488 trainings were open (out of fold, FD004, dualmixer without age, seed 4). They and the two
   trainings of item 4 were finished after the limit, in about 15 minutes, so that every model has all five seeds.
