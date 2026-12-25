# PLAN of the trained competitors (the networks step), written before any training on the real data
Written UTC: 2026-12-23T22:53:58Z. Author of the plan: a separate session of the AI system. Brief: a brief of 23 December 2026.
Before this plan only these things ran: timing of networks on random numbers, unit tests on synthetic machines, evaluate.py on made-up predictions, counting of rows.

## 1 Question
Our replacement rule works with any predictor. Do trained models, with the same rule and the same allowed rate of
failures in service, waste less life than others, and does a lower RMSE mean less waste? No direction is assumed. Our
own method is not run here (its per-cycle predictions were not supplied); the files written here make that comparison possible.

## 2 Data
C-MAPSS FD001 to FD004, 14 sensors (2,3,4,7,8,9,11,12,13,14,15,17,20,21). Two GitHub copies compared byte by byte;
hashes in DATA_MANIFEST.json (hash below). Counted in the files: 100, 260, 100, 249 training and 100, 259, 100, 248 test machines
(the brief says 248 training machines for FD004; the file has 249). In Colab the official NASA file is used and compared.

## 3 Protocol
- Label min(125, cycles to failure). Predictions clipped to [0,125] for RMSE and score only; saved unclipped.
- z-score per operating condition (key: rounded first setting), statistics from the machines of the fit only; |z| limited to 10.
- Window w of 30 or 50 cycles (a hyperparameter), short histories padded with copies of the machine's first row. So every cycle of every
  machine has a prediction. The variant without age can still see from the padding that a machine is younger than w cycles.
- Variant "age": the cycle number / 200 as one more input. Variant "no age": without it. Hyperparameters are shared by both.
- Models: ridge, gbm (LightGBM), mlp (these three on window statistics: last value, mean of last 5, mean, spread, slope), cnn (Li 2018),
  lstm (Zheng 2017), cnnlstm (Kong 2019), tcn (Bai 2018), transformer (small encoder), dualmixer (Fu et al. 2024, MIT code, layers copied,
  without its contrastive loss). One recent open model instead of up to two: CPU time.
- Networks: AdamW, one-cycle learning rate, batch 128, mean squared error, gradient norm 1, fixed number of steps, no early stopping,
  no selection on any held-out result. Passes over the data: 6 (FD001, FD003), 3 (FD002, FD004).
- Hyperparameters: 5 configurations per model and data set (list drawn by a fixed seed, in models.py), 2-fold cross-validation over training
  machines, variant without age, seed fixed; criterion RMSE over cycles after 30. Same number of configurations and folds for every model.
- Budget rule: the chosen configuration of each network is trained once more with 2.5 times the passes on FD001 and FD004 (same folds).
  If the cross-validated RMSE falls by more than 0.3 cycles, that network uses 2.5 times the passes on FD001+FD003 or FD002+FD004.
- 5 seeds. final: fit on all training machines, predict test machines. oof: 5 folds over machines, folds change with the seed.
- Test numbers are computed by evaluate.py only, after all training; every reading is logged in TEST_READ_LOG.txt.

## 4 Decision study
- Machine i lives T_i cycles. Lead time L. Score s_i = smallest prediction over cycles 1..T_i-L (so T_i-L is the last safe cycle).
  Threshold q = ceil((n+1)(1-alpha))-th smallest score. The spare is ordered at the first cycle with prediction <= q and used L cycles later.
  Failure in service: no order until T_i-L. Waste: T_i - L - order cycle, over machines replaced in time.
- L in {5,10,20}, alpha in {0.05,0.10,0.20}. Primary setting: L=10, alpha=0.10.
- Valid version: predictor fitted on one half of the machines, threshold from machines of the other half. For the networks 200 separate trainings
  per model and data set are too many for 2 CPU cores: 5 random halvings, both directions = 10 fitted predictors, each with 20 random splits
  of the other half into calibration (80 %) and judged machines (20 %) = 200 splits. In addition every machine of the other half is judged
  with the threshold of all remaining ones (leave one out); this uses all machines and is the primary table. Only the variant with age.
- Out-of-fold predictions with leave-one-out thresholds are reported too; the proof does not cover them.
- At equal failure rate: one threshold per model set on the same machines so that floor(alpha n) machines fail (descriptive).
- Reference without any model: replacement at a fixed age, threshold by the same rule.
- Cost metric M of Kamariotis et al. (arXiv 2306.03759, eq. 2, 6, 8): cost rate = mean cost / mean cycles run, relative excess over
  perfect prognostics; c_p/c_c in {0.1,0.2,0.5}. Our grid is 1 cycle and perfect replacement falls on the last cycle T_i.
- Lateness: mean of predicted minus true life in the last 50, 30, 20, 10 cycles, per machine and then over machines, out of fold.

## 5 Uncertainty baseline
Split conformal, absolute residual of the capped life, one random cycle per calibration machine, the same 10 predictors and 20 splits each;
coverage on one random cycle per judged machine, width, and coverage in the last 30 cycles.

## 6 Statistics
Paired bootstrap over machines, 10,000 draws, 95 % percentile intervals, two-sided p. Reference per data set = model with the lowest out-of-fold
RMSE on training machines. Three families per data set (test RMSE at the last cycle, waste, M at the primary setting), Holm within each family.
A fourth family: with age against without age. The intervals hold for the fitted predictors; spread over seeds is reported beside them.

## 7 Stop rule
Jobs run in the order seed 0, 1, ... so that a stopped run has complete seeds. Limit 14 hours of wall clock for the main stage.
Changes after this point are listed in DEVIATIONS.md. A result where the networks win is reported in the same way as one where they lose.

## 8 Hashes (sha256) at the time of writing
    b5189d5be35c61b6dfaf15b86a7936cdb79981cf6d3ebd097101af3b70eefb07  data.py
    5ad39761554f3525f6726cc44d51cd7002d7813f2b3191ae7a69cb41e1751a50  models.py
    d37d5a13dc5abe082a85173b05a457c4e25a71d1fa98d9717d4451bda28de97e  train.py
    8a45b67d6bb8ec4fc667f417c0896818ac14f5adb48aee2fa26425c1b570af44  run.py
    a73f6b3eb9508592bb83663a6013ae4bd9fc64a6eba08838a9fc8192991fbc0a  decide.py
    5b630140fef4a1d247b39bb67b13671d53e33dbdb5814e41208f9eb147352c52  evaluate.py
    ec188db37bcbca45749746ac329a4cfe7ec262f72c3ec594cc38c6d94cf7dcf6  DATA_MANIFEST.json
    65f075d1e1c0cb7b2329de65ab6156594fe7321dbaa840f34cc9bb428bdc3a55  tests/test_nets.py
