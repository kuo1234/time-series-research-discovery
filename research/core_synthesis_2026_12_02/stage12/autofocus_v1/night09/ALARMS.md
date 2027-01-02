# NIGHT09 C1–C3 alarm diagnostic

Call `alarms.evaluate(y, baseline, candidate)` per series with aligned finite 1-D arrays: binary labels, raw M2 scores, raw candidate scores. Empty inputs return all zeros.

Each score series gets its **own** threshold. As in `../vit_parallel4/code/legacy.py` (`hcurve` Bi and `thresh`), average forward and time-aligned backward adjusted EWMAs with uncapped span `max(1, T//100)`. Alarm where `h > mean(h) + ndtri(0.9) * std(h, ddof=0)`. Fixed alpha 0.1 does not fix the alarm budget.

- `alarms`: candidate positive runs; `empty`: runs overlapping no label; `normal`: all flagged normal points, including those in mixed runs.
- `covered_*`: label runs touched by the candidate. `lost_*` and `gain_*` count M2-only and candidate-only label runs by identity, not net change. Any overlap counts once per event. `short` is 1–60 inclusive, `single` is its length-1 subset, `long` is 61+.

Run `python3 -B test_alarms.py` from `night09` with NumPy, pandas, SciPy and the adjacent `vit_parallel4` tree (test oracle only).
