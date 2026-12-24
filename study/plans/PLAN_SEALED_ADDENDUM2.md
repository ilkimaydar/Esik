# Addendum 2 to PLAN_SEALED.md (bb6b450c...), written 2026-12-24T02:57:42Z, before anybody ran our method, the check or the rule on N-CMAPSS or BBOXX
The program is written and was tested on synthetic data only (job5/sealed.py). This text fixes what the plan and addendum 1 left open. The list of SHA-256 follows in addendum 3 right before the start, after RUL-22 to RUL-25 are back.

## RUL-31, N-CMAPSS
1. One row per flight: means of the 14 signals and of the 4 flight conditions over the samples at 0.9 or more of the largest altitude of that flight. Correction: linear regression of each signal on the 4 conditions, fitted on flights 1 to 15 of the past engines. The distance is learned with 200 neighbours, because a past half holds only about 3,700 flights.
2. A: 50 random halves of the 99 engines, in 10 of them also boosted trees on the same states. B: one evaluation per new file with all past files of addendum 1, trees included.
3. Monitors: relative and absolute distance; the same with whitened states ("scaled"); Mahalanobis distance and residual chart, both forms. The criterion of B is judged with the relative distance; beside it stands the monitor that RUL-25 selects by the rule of job4/PLAN_JOBS_ADDENDUM2.md. All are printed.
4. For every monitor the flight of its call is stored for every new engine of B and compared with the flight at which the fault begins.
## RUL-32, BBOXX
5. One row per day from the activation to the end, seven daily readings; a day without data repeats the last known state. Settings by replay of the repaired batteries of the library, error judged from day 400 on: window 28 or 56 days, degree 0 or 1, age weight 0, 0.03 or 0.1, K 100, 300 or 1,000; no cap.
6. **Whose failures count.** The promise of Theorem 5 is about all new batteries that live at least L + 400 days. Those still running have an unknown fate, so the share that fails in service is estimated by Aalen and Johansen's method (planned call, failure in service, still running), on the scale of the last safe day. S1 is judged with this share. The share of the batteries repaired in the record that were not called in time is printed beside it; it can exceed the level without a contradiction, because only half of the fleet was repaired.
7. Past batteries that are known to have lived less than L + 400 days are left out of the calibration, running ones that have not reached L + 400 days enter with an infinite score (the conditional form of Theorem 5).
8. Early entrants: the 2/alpha past batteries with the longest time between activation and 2020-09-15 (20 or 10). Age limit: the shortest of these times plus 1 minus L.
9. The weights of Raszka et al. are not run apart: without configuration groups all weights are equal, and their rule becomes the age-limit rule on the units that could be observed up to the limit.
10. Age rules: the largest age that keeps the level on the repaired past batteries, and the same from the Kaplan-Meier curve of the past half. S2 compares with the best age rule in hindsight: the largest fixed age whose share of missed repairs among the new batteries is not above that of the rule.
11. No check of unknown modes is run here, since no new mode is known to occur; item 10 of addendum 1 is without object.
12. Trees, on the states of the repaired batteries, in 10 of the 50 splits.
