# PLAN_R2 (the writing step), written 2026-12-24T15:05:39Z: is the 97 percent a property of the cut at 125 cycles?
Question of a second review (a file of ours, M1; a note of ours, R1). All predictors of the manuscript learn and give remaining lives cut at 125 cycles, as is usual for C-MAPSS. An engine with an unrecorded failure mode looks young, so its prediction stays at the cap. Without a cut the age, which is a part of every state, could pull the prediction down, and a part of the engines might be called.

**Read before writing:** all runs of the short set (RUL-S1 to S10), both closed sets, and the reports of this review. **Not known:** any result for engines with uncut lives. The cells were run with uncut lives (RUL-S3a), but without an unrecorded mode.

**One job, RUL-S11_uncut_lives, about 7 minutes with 8 processes (own limit 25).** The program of RUL-S10 (lead/job11) with three changes, all in lead/job12: (1) RUL_UNCUT=1 sets the cut of the engines to none, for the library, the slopes of the learned distance, the choice of the settings, the trees, the average of similar machines and all predictions; nothing else changes. (2) One more rule, "states or age": call at the threshold or at the age limit of the same level, whichever comes first (row that a review of the draft asked for). (3) RUL_INSIDE=1 runs only the four cases in which one failure mode of FD003 or FD004 is left out of the records, 349 new engines in all, with the divisions of RUL-S2: tasks 0, 1 and 2 with two divisions each, first division of every task with all predictors. No monitor runs, because no monitor uses the cut.
The job runs the same four cases twice: first with the cut (control), then without.

**Control.** With the cut, the rows of the nearest states, the plane, the mean, the trees, the other predictors and the age must equal the stored rows of RUL-S2 in the three cases with the same number of divisions (FD003 both ways, FD004 with the second mode recorded). If they do not, the job is not used.

**Measure.** Share of the 349 engines with the unrecorded mode that are not called in time, lead time 30 cycles, promised level 10 percent, every engine once (its mean over the divisions), bootstrap over engines. Beside it: share never called, the rule "states or age", the same for boosted trees and the average of similar machines, and, for the engines with the recorded mode in the same cases, share that fails and unused cycles.

**Statement R2a, fixed now.** With uncut lives at least 80 percent of the 349 engines still fail with the threshold alone (nearest states).
- Holds: the misses are no property of the cut. Section IX-C then prints the share with uncut lives in place of the sentence "uncut lives might make some of the missed calls".
- Fails: the abstract, the introduction, Section VIII-E and the conclusion name the cut beside the 97 percent, and Section VIII-E prints both shares.
**Statement R2b.** On the engines with the recorded mode in the same cases the uncut version leaves more unused life than the cut one (no decision depends on it).
Whatever comes out is printed. The manuscript does not wait for the job: its present sentence is true without it.
