# Addendum 6 to job4/PLAN_JOBS.md (fifth version, 5aa9ef85...) and to addendum 5 (a6654864...), written 2026-12-24T07:20:42Z
None of the jobs of addendum 5 has started (whoever starts the run's machine is taken until about 11:00Z), so their program is extended once more. **Seen since addendum 5:** one split each of "FD004, mode 2 left out" and FD001 to FD003 at full size (plan hashed before; without a check all engines of the unknown mode fail, with it none; known mode: plane 12 of 56, mean 1 of 56 not in time); short tests with 40 and 60 engines and synthetic cells (never reported). In one of these short tests two records of a new mode raised the unused life of the other machines from 5 to 64 cycles; this suggested section 1.

## 1. New rule: threshold and monitor calibrated together (MATH.md version 6, Theorem 6)
Until now threshold and monitor had their limits separately. New rows "states with <monitor>" (for plane, mean, trees and vote with the two distance checks as well, "states slack with <monitor>" with the slack): a past machine that the monitor would have called in time gets the score minus infinity, because it needs no protection by the threshold. The promise alpha then covers both together, and the threshold is never higher than before. Proof for separate sets: Theorem 6. Rows "states split with check own start" (RUL-23) are this form; all others use leave-one-out scores and are measured.
- **J1 (level).** RUL-23, main lead time, level 0.1: the share not replaced in time under "states with check own start" is at most 0.12, pooled over the four engine sets, and over the cells.
- **J2 (price).** The threshold cannot be higher; so "less unused life" is no finding. Reported: how much less than "states + check own start", with intervals, on the six sets.
- **J3 (first failures).** RUL-25d. Extra unused life of machines like the past ones = their unused life with q records of the new mode minus that without records. If the separate rule ("states + check own start") has an extra of at least 2 cycles on the mean of the four cases at q = 5, the joint rule has at most half of it, and the share of machines of the new mode that are not replaced in time is at most 0.05 higher. If the extra is smaller, J3 is without object, and the manuscript says that the first records do not disturb the threshold.
The relative distance stays the check of the manuscript unless addendum 2 decides otherwise; then J1 to J3 are printed for the chosen monitor too.

## 2. Three kinds of new machines in the shift cases
In RUL-25c and 25d the 20 percent of the past fleet that are held out in every split are now judged as well. Rows are printed apart for machines like the past ones (kind 0), machines of a new fleet or batch with a known mode (kind 1) and machines with the unknown mode (kind 2; in fleets with a rare mode: the rare one). The pooled number of D4, N1, N3, N5 counts kind 2 only, N6 and N7 use kinds 1 and 2; nothing in them changes. New is the reference: the same thresholds on machines like the past ones.

## 3. More rows and measures, no new statement
- Threshold equal to the lead time, that is no calibration ("<predictor> at the lead time"), at every lead time.
- Signed error by remaining life and over the last 5 percent of life for every predictor and new machine (err_*.npz; figure of RQ2).
- The level that the threshold with the lowest cost on the past machines stands for.
- Slack for every predictor in RUL-25; relative Mahalanobis distance, residual chart and scaled distance also in RUL-23 and in RUL-25d; the age limit after a call for every relative monitor.
- RUL-25d: trees, whole machines and local fit over machines in one of two splits, so that N4 can be read for every predictor.
Everything else (splits, seeds, settings, hypotheses, limits on time) is as in the plan and addendum 5.
