"""Prediction files for others: one .npz per model and variant (out-of-fold and test), one per model for the half splits.
  python pack.py --out OUT --dest PREDICTIONS"""
import argparse, os, sys   # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D, evaluate as E, models as M, run as R   # noqa: E402,E401


def index(sps):
    """data (1..4), split (0 train, 1 test), machine, cycle, true_life (not capped)."""
    c = [np.concatenate(x) for x in zip(*[(np.full(len(s.unit), int(n[-1]), np.uint8), np.full(len(s.unit), k, np.uint8), s.unit.astype(np.uint16),
                                           s.cycle.astype(np.uint16), s.rul.astype(np.uint16)) for n, k, s in sps])]
    return dict(zip(("data", "split", "machine", "cycle", "true_life"), c))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--dest", required=True)
    a.add_argument("--chosen", default=os.path.join(HERE, "CHOSEN.json"))
    a = a.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    S = E.Store(a.out, a.chosen)
    sets = {ds: D.load(ds) for ds in R.SETS}
    ix = index([(ds, k, sets[ds][k]) for ds in R.SETS for k in (0, 1)])
    ih = index([(ds, 0, sets[ds][0]) for ds in R.SETS])
    note = "predicted life in cycles, not clipped, trained on min(125, life)"
    for m in M.MODELS:
        for age in (True, False):
            col, seeds = [], []
            for s in R.SEEDS:
                p = []
                for ds in R.SETS:
                    p += [S.oof(sets[ds][0], ds, m, age, s), S.get("final", ds, m, age, 0 if m == "ridge" else s, 0)]
                if all(x is not None for x in p):
                    col.append(np.concatenate(p).astype(np.float16))
                    seeds.append(s)
            if col:
                np.savez_compressed(os.path.join(a.dest, f"pred_{m}_{'age' if age else 'noage'}.npz"), pred=np.stack(col), seeds=np.array(seeds),
                                    note=note + "; rows = index arrays; train rows out of fold (5 folds over machines), test rows from the fit on all training machines", **ix)
        col, name = [], []
        for r in R.SEEDS:
            for q in (0, 1):
                p = [S.half(sets[ds][0], ds, m, r, q)[0] for ds in R.SETS]
                if all(x is not None for x in p):
                    col.append(np.concatenate(p).astype(np.float16))
                    name.append(f"halving {r}, trained on half {q}")
        if col:                                          # the two directions of a halving are stored in one row: every machine once
            mg = np.stack([np.where(np.isnan(col[i]), col[i + 1], col[i]) for i in range(0, len(col), 2)])
            by = np.stack([np.isnan(col[i]) for i in range(0, len(col), 2)])      # True: predictor trained on half 1
            np.savez_compressed(os.path.join(a.dest, f"half_{m}_age.npz"), pred=mg, trained_on_half_1=np.packbits(by, axis=1), halvings=np.array(name[::2]),
                                note=note + "; training rows only; every machine is predicted by the predictor of the half it does not belong to; np.unpackbits(x, axis=1)[:, :n]", **ih)
    for f in sorted(os.listdir(a.dest)):
        print(f, os.path.getsize(os.path.join(a.dest, f)))


if __name__ == "__main__":
    main()
