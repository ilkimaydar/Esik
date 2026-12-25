"""Writes RUN_NETS_IN_COLAB.ipynb with the source inside (base64)."""
import base64, io, json, os, sys, tarfile, textwrap   # noqa: E401
import nbformat as nb
HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = ["data.py", "models.py", "train.py", "run.py", "decide.py", "evaluate.py", "pack.py", "colab_main.py", "requirements.txt", "README.md", "DATA_MANIFEST.json",
        "CHOSEN.json", "REFERENCE.json", "tests/test_nets.py", "third_party/dual_mixer/LICENSE"]


def main(dest, quick_min, full_h):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        for f in KEEP:
            t.add(os.path.join(HERE, f), "nets_src/" + f)
    blob = "\n".join(textwrap.wrap(base64.b64encode(b.getvalue()).decode(), 160))
    n = nb.v4.new_notebook(metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
    n.cells = [
        nb.v4.new_markdown_cell(f"""# Trained competitors for remaining useful life on C-MAPSS

Nine models (ridge, LightGBM, MLP, CNN, LSTM, CNN-LSTM, TCN, Transformer, Dual-Mixer), one protocol, one replacement rule. **Runtime > Run all.** CPU runtime, no login, no Drive.

* `QUICK`: one seed, recorded hyperparameters. All nine models on FD001 and FD004, seven on FD003, five on FD002 (the slowest networks are left out there); the replacement rule on FD001 for the seven faster models. Measured: {quick_min} minutes on 2 CPU cores of the development machine (not on Colab).
* `FULL`: hyperparameter search, five seeds, out-of-fold predictions. Measured: about {full_h} hours on 2 CPU cores, which is longer than one usual Colab session. A stopped run continues when the cell is run again in the same runtime; the primary results (input age) come before the variant without age.

Numbers of networks differ slightly between processors and versions, so PASS means: inside the recorded range of the seeds, widened by that range or by 1 cycle."""),
        nb.v4.new_code_cell("MODE = 'QUICK'   #@param ['QUICK', 'FULL']"),
        nb.v4.new_code_cell("import subprocess, sys, importlib.metadata as md\n"
                            "for p, v in (('lightgbm', '4.7.0'), ('pytest', None), ('h5py', None)):\n"
                            "    try: md.version(p)\n"
                            "    except md.PackageNotFoundError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', p + (f'=={v}' if v else '')], check=True)\n"
                            "print(sys.version.split()[0], {p: md.version(p) for p in ('numpy', 'torch', 'lightgbm', 'pytest', 'h5py')})"),
        nb.v4.new_code_cell(f'SRC = """\n{blob}\n"""\nimport base64, io, tarfile\ntarfile.open(fileobj=io.BytesIO(base64.b64decode(SRC))).extractall(".")\nprint("source unpacked")'),
        nb.v4.new_code_cell("p = subprocess.Popen([sys.executable, '-u', 'nets_src/colab_main.py', MODE], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                            "for line in p.stdout: print(line, end='')\n"
                            "assert p.wait() == 0"),
        nb.v4.new_markdown_cell("""### Other data sets
`load(name)` returns (train, test). For N-CMAPSS, put the `.h5` file into the runtime and give its path. The reader was tested only on a synthetic file of the same layout.
```python
import sys; sys.path.insert(0, 'nets_src')
import data, models, train
tr, te = data.load('N-CMAPSS_DS02-006.h5')
pred, info = train.fit_predict('lstm', models.DEFAULT['lstm'], tr, tr.units, [(te, te.units)], seed=0, age=True, epochs=50)
```"""),
    ]
    nb.validate(n)
    nb.write(n, dest)
    print(dest, os.path.getsize(dest))


if __name__ == "__main__":
    main(*sys.argv[1:4])
