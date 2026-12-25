# Trained competitors for remaining useful life on C-MAPSS (the networks step)
Nine models under one protocol, their predicted life at every cycle, and a replacement rule with a proven failure rate that works with any of them.

Files: `data.py` (load(name), hashes, scaling, windows), `models.py` (networks, search space), `train.py` (one fit), `run.py` (resumable jobs), `decide.py` (rule, cost
metric M, conformal radius), `evaluate.py` (all tables; the only place where test predictions are scored), `pack.py` (prediction files), `colab_main.py`,
`build_notebook.py`, `tests/`, `CHOSEN.json` (hyperparameters), `REFERENCE.json` (recorded test RMSE), `DATA_MANIFEST.json` (sizes, hashes), `DEVIATIONS.md`.

    pip install -r requirements.txt      # own environment; in Colab use the notebook, which keeps Colab's numpy and torch
    python -c "import data; print(data.fetch('CMAPSSData'), data.check('CMAPSSData'))"
    export CMAPSS_DIR=$PWD/CMAPSSData
    python -m pytest -q tests
    for s in hpo window budget; do python run.py --out OUT --stage $s; done
    python -c "import run; run.choose('OUT', 'CHOSEN.json')"
    python run.py --out OUT --stage main
    python evaluate.py --out OUT --res RESULTS && python pack.py --out OUT --dest PREDICTIONS

Prediction files (`np.load`): `pred` has one row per seed and one column per (data set, split, machine, cycle); the index arrays `data` (1..4), `split` (0 training,
1 test), `machine`, `cycle`, `true_life` (not capped) are in the same file. Training rows are out of fold, test rows come from the fit on all training machines.
`half_*`: training rows only, every machine predicted by the model of the half it does not belong to. Values are not clipped; models were trained on min(125, life).

To judge another predictor with the same rule: `decide.leave_one_out(pred, start, stop, life, L, alpha)` with predictions ordered by machine and cycle.

Another data set: add a branch to `data.load` that returns two `Split` objects. N-CMAPSS `.h5` files are read already (tested on a synthetic file only).

`models.py` contains layers of Dual-Mixer from github.com/fuen1590/PhmDeepLearningProjects (MIT, licence in `third_party/dual_mixer/LICENSE`).
The C-MAPSS data belong to NASA (Saxena, Goebel, Simon, Eklund 2008) and are not part of this package.
