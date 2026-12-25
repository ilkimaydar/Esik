# PLAN: our predictors on the halves of the trained models (the repair step)
Written before any prediction of our methods existed on these halves. The plan of the trained models is PLAN.md in this folder (sha256 39155389..., 2026-12-23T22:53:58Z).

**Seen before writing.** The report and the result tables of the trained models (results/NETS_REPORT.md and the CSV files, among them unused life at every lead time), and all results of the article. Not seen, because not computed: anything of our predictors under the protocol of the trained models.

**Question.** How much life do our predictors leave unused under exactly the protocol of the nine trained models, that is with a predictor from one half of the training engines and a threshold from the other half? The article and the trained models use different protocols, so their numbers must not stand side by side; this run closes the gap.

**Data and halves.** Training engines of FD001 to FD004 (100, 260, 100, 249). The five halvings of the trained models: numpy default_rng(5000 + r).permutation(engine numbers), every second engine, r = 0 to 4 (run.py of nets_src.tar.gz); they are checked against the halves stored in the half_*.npz files. Both directions, so 10 fits per set and 40 in all.

**Predictors.** Programs of the article (lead/job12: rul.py, tasks.py), unchanged. Nearest states (mean or plane, the one with the lower leave-one-out error on the library half), the mean and the plane apart, and the machine average. Scaling, condition factors, learned distance, and all settings come from the library half alone, chosen from the ranges of the main runs (grid(d, True)). Remaining lives are cut at 125 cycles.

**Rule.** As in decide.py of the trained models: score = smallest prediction from cycle 1 to T - L, threshold for engine i from the scores of the other engines of its half, rank ceil((n + 1)(1 - 0.1)); lead times 10 and 30 cycles, promised level 10 percent. Unused life = T - L - cycle of the call, mean over the engines called in time, then over the five halvings, then over the four sets. The share of failures is 9.9 percent for every predictor by construction.

**Check.** The same program counts the nine trained models again from the half_*.npz files. It has to give the values of results/decision.csv within 0.05 cycles; otherwise nothing is reported.

**Comparison.** Difference to the nearest states for each trained model on the same engines and halves, 95 percent interval from 4,000 resamples of the engines of every set, thresholds kept (so the interval holds for the fitted predictors). At each of the two lead times one table row per predictor.

**What is reported.** Every row, at both lead times, whatever its order. No direction is expected. Nothing is tuned on the result. The test error (last recorded cycle of the test engines, labels cut at 125) stands beside it: for the trained models from results/accuracy.csv, for our predictors from the benchmark of the supplement; both were trained on all training engines of the set and judged on the same test engines.

**Stop rule.** One run. A crash may be repeated with a note here.
