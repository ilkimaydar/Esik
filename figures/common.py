"""common.py: paths and fixed looks of the figures 4 to 8. They read results_esik/tables and study/results and write into the folder FIGURE_FOLDER."""
import csv, os, sys
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figstyle as fs
RES = os.path.join(HERE, "..", "results_esik", "tables"); DEL = os.path.join(HERE, "..", "study", "results", "final"); OUT = os.environ.get("FIGURE_FOLDER", HERE); STATUS = "final"
fs.register("vote", "trees", "mean", "network")      # ours: nearest states (blue); vote as in Figs. 1 to 3; five names keep one colour each in Figs. 4 to 8
NAME = {"ours": "nearest states", "vote": "machine average", "trees": "trees", "network": "networks", "mean": "mean", "plane": "plane"}
def rows(name, folder=RES):
    with open(os.path.join(folder, name)) as f: return list(csv.DictReader(f))
def num(x): return None if x in ("", None) else float(x)
def save(fig, name, data, alt): fs.save(fig, os.path.join(OUT, name), data=data, alt=alt, status=STATUS)
