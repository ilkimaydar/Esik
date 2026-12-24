# Addendum 1 to PLAN_SEALED.md (bb6b450c...), written 2026-12-24T02:16:04Z, before anybody ran our method, the check or the rule on N-CMAPSS or BBOXX
Sources: the data step's note 6 (failing components, last days, time stamps only) and the proof check's note e. the baseline step's RUL-12b runs only trees and rivals of the literature on N-CMAPSS. Questions, settings and criteria of the plan stay; this text only fixes how they are read. The SHA-256 list of the code follows in addendum 2 right before the start.

## RUL-31, N-CMAPSS
1. **Experiment B.** No file has a component that occurs in no other file, because DS08a and DS08c damage all five. "The files without the component of f" is read as "no failing component in common". Past files: DS01 from DS04, 05, 06, 07 (40 engines); DS02 and DS03 from DS04, 05, 06 (30); DS04 from DS01, 02, 03, 05, 06, 07 (64); DS05 and DS06 from DS01, 02, 03, 04, 07 (54); DS07 from DS01, 04, 05, 06 (40). DS08a and DS08c are never new in B and never past in B; they take part in A. The pooled criterion of B counts every new engine once.
2. **Which component fails** is read again from the health parameters in the files (T_dev, T_test), engine by engine, and printed; if an engine of DS02 or DS03 differs from the data step's table, the files decide.
3. **Check.** Window 20 flights, 10th neighbour, level 0.05, mean over the flights that exist (repair D1 of job4/PLAN_JOBS.md). The relative form measures every engine from its first 10 flights, the flights before the first decision, because the engines live 60 to 100 flights and 30 would hide the onset. Relative form first, absolute form beside it, each at its own level.
4. **Onset.** The files carry the flight at which the fault begins (hs). It is used only to judge the check: calls before it are needless, calls after it are the point; the flights between onset and call are reported.
5. **Longer flights.** DS04 holds only flight classes 2 and 3. Needless calls in A are printed by flight class.
6. The archive is used only if its MD5 is ce971aede97e824c6531c5e41e1db897.
## RUL-32, BBOXX
7. **One last day for all batteries: 2020-09-15** (load_bboxx with study_end, loaders.py 1.3, 45501082...). 462 batteries were repaired by then, 565 were still running. Days after it are cut for all, also for the 29 batteries that were repaired later.
8. **Silence is no signal.** Many repaired batteries send nothing on their last days, running ones do. The rule decides on the last known state; no reading "days since the last data" enters any predictor, rival or check.
9. **Words.** The end is "repaired for loss of capacity", a decision of a customer or of the firm, not a failure in service. The share of running batteries was chosen by the authors of the set, so no statement about a real fleet is made from it.
10. **Check with running batteries.** Its limit comes from past batteries chosen by entry date alone and followed to their repair or to the age limit; running ones may stay in the library.
## Both
11. "Ours" is the reading of the nearest states (mean or plane) with the lower replay error on the past units of the split (D3); both readings are printed.
12. Units that are not replaced in time are counted apart: never called before the end, or called late and by how much.
