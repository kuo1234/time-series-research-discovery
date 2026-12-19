"""Official test-segment metrics for every S12-PREFIX arm + the PX-A1 corner gate.

    metrics.py score [workers]   -> arms.json (8 cells, F1, F1L, L, F2) + controls.json
    metrics.py add F2-PREF [w]   -> merges the F2-PREF arm (prefix_f2pref.py) into arms.json
    metrics.py check             -> check.json; exit 0 = gate passed, 3 = gate failed,
                                    anything else = program error (uncaught exception -> 1)
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import cells as K

HERE = Path(os.environ.get("S12_PREFIX_OUT", Path.cwd()))
ARMS = K.CELLS + ["F1", "F1L", "L", "F2"]
EXTRA_ARMS = {"F2-PREF": "scores_f2pref"}
TOL = 1e-9
F1_MAX_ABS = 0.0  # same hardware, identical inputs and F1 scoring path
GATE_FAILED = 3


def arm_scores(f, x, cut, f1_prefix=None):
    """L is recomputed here from the raw series (PX-A1); the L stored by prefix.py
    (pre-amendment definition) is ignored.  f1_prefix overrides the stored F1
    calibration distribution (calib_fix.py, masked legal queries)."""
    out = {c: f[c] for c in K.CELLS}
    out["F1"], out["F2"] = f["F1"], f["F2"]
    lev = K.level_expert(x, cut)[cut:]
    cal = f["F1_prefix"] if f1_prefix is None else f1_prefix
    out["F1L"] = K.combine_level(f["F1"], cal, lev)
    out["L"] = lev
    return out


def _deps():
    import s4_metrics
    import s7_parallel_metrics as parallel
    from evaluate import b0, cohort
    from period import ROOT as PERIOD, SRC, load, sha
    return s4_metrics, parallel, b0, cohort, PERIOD, SRC, load, sha


def evaluate(signals_by_sid, workers):
    """signals_by_sid: {sid: {arm: test scores}} for 'ok' series -> {sid: {arm: metrics}}."""
    s4_metrics, parallel, b0, cohort, _, SRC, load, _ = _deps()
    meta = {r["id"]: r for r in csv.DictReader((SRC/"core/S7/inputs/dev_series_v1.csv").open())}
    cuts = {r["id"]: int(r["train_end"]) for r in cohort()}
    arms = sorted({a for d in signals_by_sid.values() for a in d})
    records, raw, lab, signals, out = [], {}, {}, {a: {} for a in arms}, {}
    for sid, d in signals_by_sid.items():
        cut = cuts[sid]
        y = load(sid, "label")[cut:]
        assert y.any()
        records.append(dict(id=sid, dataset=meta[sid]["dataset"], T=len(y),
                            family=meta[sid]["family"], train_end=0))
        raw[sid], lab[sid] = load(sid)[cut:], y
        out[sid] = {}
        for a, s in d.items():
            assert s.shape == y.shape and np.isfinite(s).all(), (sid, a)
            signals[a][sid] = s
            out[sid][a] = {"recall": b0.fixed_candidate_budget_recall(
                s, y, window=240, stride=60, nms_distance=120,
                proportions=[.01])[0]["event_recall"] if len(y) >= 240 else None}
    metrics = parallel.official_metrics_by_id(records=records, scores_by_method=signals,
        labels_by_id=lab, raw_x_by_id=raw, s4_metrics=s4_metrics, max_workers=workers)
    for a in arms:
        for sid, values in metrics[a].items():
            out[sid][a].update(values)
    return out


def trend_control(x, y, cut, lev, f1, f1l, block=240):
    """Normal slow-trend control for L (S12-PREFIX follow-up §2).

    Blocks: non-overlapping 240-point blocks of the test segment with no event label
    whose own-linear-detrended amplitude (ptp) is at most 1.1 x the prefix residual range
    (10% slack: detrending a partial cycle inflates ptp slightly), so L > 0 there comes
    mainly from level / slow-trend drift, not from shape.  Reports the
    L > 0 share and mean L on those points, and the share of them that enter the
    series' top-1% test points under F1 and under F1+L (rank-based alarm burden)."""
    from scipy.signal import detrend
    r = K.prefix_residual(np.asarray(x, float), cut)
    span = np.ptp(r[:cut])
    xt, n = np.asarray(x, float)[cut:], len(y)
    idx = []
    for s in range(0, n-block+1, block):
        if y[s:s+block].any():
            continue
        if np.ptp(detrend(xt[s:s+block])) <= 1.1*span:
            idx.append(np.arange(s, s+block))
    k = max(1, int(np.ceil(.01*n)))
    top = lambda s: np.argsort(-s, kind="stable")[:k]
    t1, t1l = np.zeros(n, bool), np.zeros(n, bool)
    t1[top(f1)] = True
    t1l[top(f1l)] = True
    normal, event = y == 0, y != 0
    out = dict(blocks=len(idx),
               normal_L_pos=float((lev[normal] > 0).mean()) if normal.any() else None,
               normal_L_mean=float(lev[normal].mean()) if normal.any() else None,
               event_L_pos=float((lev[event] > 0).mean()) if event.any() else None)
    if idx:
        i = np.concatenate(idx)
        out.update(ctrl_points=len(i), ctrl_L_pos=float((lev[i] > 0).mean()),
                   ctrl_L_mean=float(lev[i].mean()), ctrl_top1_F1=float(t1[i].mean()),
                   ctrl_top1_F1L=float(t1l[i].mean()))
    return out


def calibration_override(sid, n, cut):
    """Masked F1 calibration from calib_fix.py; mandatory for every series whose prefix
    queries have a zero-legal-reference hole after the first legal one."""
    import calib_fix as CF
    _, _, b0, _, _, _, _, sha = _deps()
    starts, first, refs = K.layout(n, cut, b0.reference_ids, b0.legal_reference_mask)
    path = HERE/"calib_fix"/(sha(sid)[:24]+".npz")
    if not CF.needs_fix(CF.legal_counts(starts, first, refs["p"], b0.legal_reference_mask)):
        assert not path.exists(), sid
        return None
    assert path.exists(), f"missing masked calibration for {sid}"
    with np.load(path) as f:
        return dict(f)


def prefix_flags(x, cut):
    if np.ptp(x[:cut]) == 0:
        return dict(const_prefix=True, iqr_zero=True)
    r = K.prefix_residual(np.asarray(x, float), cut)[:cut]
    q75, q25 = np.percentile(r, [75, 25])
    return dict(const_prefix=bool(not r.std() > 0), iqr_zero=bool(not q75 > q25))


def score(workers):
    _, _, _, cohort, _, _, load, sha = _deps()
    result, signals, controls = {}, {}, {}
    for r in cohort():
        sid, cut = r["id"], int(r["train_end"])
        with np.load(HERE/"scores"/(sha(sid)[:24]+".npz")) as f:
            if str(f["status"]) != "ok":
                result[sid] = {"status": "insufficient"}
                continue
            x = load(sid)
            calib = calibration_override(sid, len(x), cut)
            arms = arm_scores(f, x, cut, None if calib is None else calib["F1_prefix"])
            extra = dict(alpha=float(f["alpha"]), first=int(f["first"]), **prefix_flags(x, cut))
            if calib is not None:
                extra.update(calib_fixed=True, calib_points_old=int(len(f["F1_prefix"])),
                             calib_points_new=int(len(calib["F1_prefix"])),
                             F1_recompute_maxdiff=float(np.abs(calib["F1_recomputed"]-f["F1"]).max()))
        y = load(sid, "label")[cut:]
        if not y.any():
            result[sid] = {"status": "no_event", **extra}
            continue
        result[sid] = {"status": "ok", **extra}
        signals[sid] = arms
        controls[sid] = trend_control(x, y, cut, arms["L"], arms["F1"], arms["F1L"])
    for sid, d in evaluate(signals, workers).items():
        result[sid].update(d)
    for name, data in (("arms", result), ("controls", controls)):
        tmp = HERE/(name+".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(HERE/(name+".json"))


def add(arm, workers):
    _, _, _, _, _, _, _, sha = _deps()
    arms = json.loads((HERE/"arms.json").read_text())
    signals = {}
    for sid, r in arms.items():
        if r["status"] != "ok":
            continue
        with np.load(HERE/EXTRA_ARMS[arm]/(sha(sid)[:24]+".npz")) as f:
            signals[sid] = {arm: f[arm]}
            r[arm+"_alpha"] = float(f["alpha"])
    for sid, d in evaluate(signals, workers).items():
        arms[sid].update(d)
    tmp = HERE/"arms.tmp"
    tmp.write_text(json.dumps(arms, allow_nan=False))
    tmp.replace(HERE/"arms.json")


def corner(arms, old, cell):
    """Per-series |VUS-PR| gap of one corner cell to an S12-PERIOD arm, plus status checks."""
    diffs, status = {}, []
    for sid, r in arms.items():
        if r["status"] == "insufficient":
            if cell == "ppp" and old[sid]["status"] != "insufficient":
                status.append(sid)
            continue
        if r["status"] != old[sid]["status"]:
            status.append(sid)
            continue
        if r["status"] == "ok":
            diffs[sid] = abs(r[cell]["VUS-PR"]-old[sid]["VUS-PR"])
    d = np.array(list(diffs.values()), float)
    over = sorted((k for k, x in diffs.items() if x > TOL), key=lambda k: -diffs[k])
    return dict(n=len(d), max=float(d.max()) if len(d) else None, over_tol=len(over),
                status_mismatch=status, worst=[[k, diffs[k]] for k in over[:20]],
                quantiles=np.quantile(d, [.5, .9, .99, 1]).tolist() if len(d) else [])


def gate(arms, fix240, fix240_pref, p1_gaps):
    """PX-A1 (616984e).  Returns (check dict, exit code 0 / GATE_FAILED).

    Gate: ppp VUS-PR within 1e-9 of FIX240-PREF on every series and the same
    insufficient / no-event statuses; fff point scores bit-identical to the same-host
    A6000 P1 OFF re-encode on every scored series.  fff vs FIX240 (S7 B0 scored on
    another host) is reported under gate_deviation and does not gate."""
    out = {"fff": dict(reference="FIX240", **corner(arms, fix240, "fff")),
           "ppp": dict(reference="FIX240-PREF", **corner(arms, fix240_pref, "ppp"))}
    gaps = list(p1_gaps.values())
    out["fff_vs_probes_P1_OFF_points"] = dict(
        n=len(gaps), max_abs=max(gaps) if gaps else None,
        identical=int(sum(g == 0 for g in gaps)))
    out["original_rule_pass"] = bool(
        out["fff"]["over_tol"] == 0 and out["ppp"]["over_tol"] == 0
        and not out["fff"]["status_mismatch"] and not out["ppp"]["status_mismatch"])
    out["gate_deviation"] = dict(rule="fff vs S12-PERIOD FIX240 VUS-PR <= 1e-9 (c19f254 §2)",
                                 replaced_by="PX-A1 (616984e)", n=out["fff"]["n"],
                                 over_tol=out["fff"]["over_tol"], max=out["fff"]["max"])
    expected = sum(r["status"] != "insufficient" for r in arms.values())
    ok = (out["ppp"]["n"] > 0 and out["ppp"]["over_tol"] == 0
          and not out["ppp"]["status_mismatch"] and not out["fff"]["status_mismatch"]
          and len(gaps) == expected and len(gaps) > 0
          and out["fff_vs_probes_P1_OFF_points"]["identical"] == len(gaps))
    out["pass"] = bool(ok)
    return out, 0 if ok else GATE_FAILED


def summary(out):
    """One-line, type-safe digest of check.json for the log."""
    s = {"pass": out["pass"], "original_rule_pass": out["original_rule_pass"]}
    for k in ("fff", "ppp", "gate_deviation"):
        s[k] = {x: out[k].get(x) for x in ("n", "max", "over_tol")}
    s["fff_vs_P1_OFF"] = dict(out["fff_vs_probes_P1_OFF_points"])
    return json.dumps(s)


TARGETS = {
    'TSBADU::005_NAB_id_5_Traffic_tr_594_1st_1645': 594,
    'TSBADU::013_NAB_id_13_Traffic_tr_623_1st_2084': 623,
    'TSBADU::026_NAB_id_26_Traffic_tr_624_1st_2261': 624,
    'TSBADU::147_MSL_id_8_Sensor_tr_590_1st_690': 590,
}
CALIB_VERSION = '95f927bc7cb1d3c941cc78e5812779b4abca7c1fff9f12139849267a106e674a'
LEGACY_VERSION = '101900de057fd398877a32971c2714cfeb55225b569e4cbd60110c14e88683ba'


class CalibrationError(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise CalibrationError(reason)


def validate_file(sid, cut, data, baseline, record, version):
    require(TARGETS.get(sid) == cut and str(data['sid']) == sid and int(data['cut']) == cut
            and str(data['version']) == version, 'identity/cut/version: '+sid)
    counts = [2, 1, 0, 0, 1, 2] if cut < 600 else [3, 2, 1, 0, 1, 2, 3]
    covered = np.zeros(cut, bool)
    for i, count in enumerate(counts):
        if count:
            covered[i*60:i*60+240] = True
    cal = data['F1_prefix']
    require(np.array_equal(data['legal_counts'], counts) and record['first'] == len(counts)
            and np.array_equal(data['positions'], np.flatnonzero(covered))
            and cal.shape == (int(covered.sum()),) and np.isfinite(cal).all()
            and record['calib_points_new'] == len(cal)
            and record['calib_points_old'] == len(baseline['F1_prefix']), 'coverage: '+sid)
    f1, rerun = baseline['F1'], data['F1_recomputed']
    require(f1.shape == rerun.shape and f1.size > 0, 'F1 length: '+sid)
    diff = float(np.max(np.abs(f1-rerun)))
    require(diff <= F1_MAX_ABS and record['F1_recompute_maxdiff'] == diff, 'F1 mismatch: '+sid)
    return dict(cut=cut, counts=counts, covered=int(covered.sum()), max_abs=diff)


def audit_calibration(arms, legacy=False):
    _, _, _, cohort, _, _, _, sha = _deps()
    rows = {r['id']: r for r in cohort()}
    folder = HERE/'calib_fix'
    version = LEGACY_VERSION if legacy else CALIB_VERSION
    require(hashlib.sha256((HERE/'calib_fix.py').read_bytes()).hexdigest() == version,
            'unexpected calibration source')
    require(set(rows) == set(arms) and set(TARGETS) == {k for k,v in arms.items() if v.get('calib_fixed')}
            and set(folder.glob('*.npz')) == {folder/(sha(k)[:24]+'.npz') for k in TARGETS},
            'unexpected or missing overrides')
    log = (HERE/'calib_fix.log').read_text() if legacy else ''
    details = {}
    for sid, cut in TARGETS.items():
        name = sha(sid)[:24]+'.npz'
        require(int(rows[sid]['train_end']) == cut and rows[sid]['half'] == 'dev'
                and arms[sid]['status'] == 'ok', 'cohort: '+sid)
        try:
            with np.load(folder/name) as file, np.load(HERE/'scores'/name) as baseline:
                data = dict(file)
                if legacy:
                    require(not {'sid','cut','version'}.intersection(data) and 'CALIB_DONE' in log
                            and f" calib {sid} {data['legal_counts'].tolist()} {len(data['positions'])}" in log,
                            'legacy provenance: '+sid)
                    data.update(sid=sid, cut=cut, version=version)
                details[sid] = validate_file(sid, cut, data, baseline, arms[sid], version)
        except KeyError as exc:
            raise CalibrationError(f'{sid}: missing {exc}') from exc
    return dict(version=version, legacy=legacy, targets=details, tolerance=F1_MAX_ABS,
                unchanged=sum(r['status']=='ok' for r in arms.values())-len(details))


def compare_calibrations():
    # CPU replay on the score host. Only JSON goes to stdout for collect.sh.
    from contextlib import redirect_stdout
    _, _, b0, _, _, _, load, sha = _deps()
    arms = json.loads((HERE/'arms.json').read_text())
    check_data = json.loads((HERE/'check.json').read_text())
    require(check_data['pass'], 'corner check failed')
    audit = audit_calibration(arms, legacy='calibration' not in check_data)
    signals = {}
    for sid, cut in TARGETS.items():
        row = audit['targets'][sid]
        name = sha(sid)[:24]+'.npz'
        lev = K.level_expert(load(sid),cut)[cut:]
        y = load(sid,'label')[cut:]
        signals[sid] = {}
        with np.load(HERE/'scores'/name) as main, np.load(HERE/'calib_fix'/name) as fixed:
            for key, src in [('old',main),('new',fixed)]:
                cal = src['F1_prefix']
                score = K.combine_level(main['F1'],cal,lev)
                signals[sid][key] = score
                alarm = b0.fixed_candidate_budget_recall(score,y,proportions=[.01])[0]
                row[key] = dict(n=len(cal), quantiles=np.quantile(cal,[.25,.5,.75]).tolist(),
                                starts=alarm['selected_starts'])
    with redirect_stdout(sys.stderr):
        metrics = evaluate(signals,2)
    for sid, pair in metrics.items():
        for key, vals in pair.items():
            audit['targets'][sid][key].update(vals)
        for m in ('VUS-PR','AUC-PR','recall'):
            require(abs(pair['new'][m]-arms[sid]['F1L'][m]) <= TOL,'F1L replay: '+sid)
    # Original run used residual std only. Replay raw constants without fitting
    # a numerically nonzero trend on a constant; no GPU or token cache needed.
    audit['constant_prefix'] = {}
    constants = {}
    for r in _deps()[3]():
        sid, cut = r['id'], int(r['train_end'])
        x = load(sid)
        if np.ptp(x[:cut]) != 0:
            continue
        row = audit['constant_prefix'][sid] = dict(status=arms[sid]['status'])
        if row['status'] != 'ok':
            continue
        with np.load(HERE/'scores'/(sha(sid)[:24]+'.npz')) as f:
            zero = np.zeros(len(x)-cut)
            mix = K.combine_level(f['F1'],f['F1_prefix'],zero)
            constants[sid] = dict(L=zero,F1L=mix)
            row['control'] = trend_control(x,load(sid,'label')[cut:],cut,zero,f['F1'],mix)
    if constants:
        with redirect_stdout(sys.stderr):
            corrected = evaluate(constants,2)
        for sid, pair in corrected.items():
            audit['constant_prefix'][sid]['scores'] = pair
    print(json.dumps(audit,ensure_ascii=False,allow_nan=False))


def check():
    _, _, _, _, PERIOD, _, _, sha = _deps()
    arms = json.loads((HERE/"arms.json").read_text())
    fix = json.loads((PERIOD/"FIX240.json").read_text())
    pref = json.loads((PERIOD/"FIX240-PREF.json").read_text())
    probe = PERIOD.parent/"S12_PROBES"/"points"
    gaps = {}
    for sid, r in arms.items():
        if r["status"] == "insufficient":
            continue
        with np.load(HERE/"scores"/(sha(sid)[:24]+".npz")) as f, \
                np.load(probe/(sha(sid)+".npz")) as g:
            gaps[sid] = float(np.abs(f["fff"]-g["OFF"]).max())
    out, code = gate(arms, fix, pref, gaps)
    try:
        out['calibration'] = audit_calibration(arms)
    except CalibrationError as err:
        out['calibration_error'] = str(err)
        out['pass'], code = False, GATE_FAILED
    tmp = HERE/"check.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(HERE/"check.json")
    print(summary(out), flush=True)
    return code


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif cmd == "add":
        add(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    elif cmd == "compare":
        compare_calibrations()
    elif cmd == "check":
        sys.exit(check())
    else:
        raise SystemExit(f"unknown command {cmd}")
