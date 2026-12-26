"""Rules of the confirmation: every gate can fail, and a fake-answer pass over rehearsal panels.

    test_confirm.py             rules only
    test_confirm.py rehearse    in a workspace whose freeze uses rehearsal roots and whose panels are encoded
"""
import sys
import numpy as np
import confirm as C

SPEC = dict(statistics=dict(seed=4218402, draws=2000, percentiles=[2.5, 97.5]),
            required_primary_checks=C.read(C.HERE/"confirm_spec.json")["required_primary_checks"])


def rules():
    n = np.full((4, 8), 40.)
    assert C.interval(np.full((4, 8), 2.), n, SPEC)["stable"]
    assert not C.interval(np.zeros((4, 8)), n, SPEC)["stable"]
    assert not C.interval(np.full((4, 8), -2.), n, SPEC)["stable"]
    one = np.zeros((4, 8))
    one[0, 0] = 30
    r = C.interval(one, n, SPEC)
    assert r["diff"] > 0 and r["leave_group"] == r["leave_family"] == 0 and not r["stable"]
    family = np.full((4, 8), -.5)
    family[2] = 4
    r = C.interval(family, n, SPEC)
    assert r["lo"] > 0 and r["leave_family"] < 0 and not r["stable"]
    good = dict.fromkeys(SPEC["required_primary_checks"], True)
    assert C.decide(good, SPEC) == "SYNTH_ADD1_PASS"
    for k in good:
        want = "STOP_UNSAFE" if k in C.SAFE else "INSUFFICIENT" if k == "MATCHED_SLOTS_PRESENT" else "NO_GAIN"
        assert C.decide(dict(good, **{k: False}), SPEC) == want
    try:
        C.decide({k: v for k, v in good.items() if k != "LOCK"}, SPEC)
    except AssertionError:
        pass
    else:
        raise AssertionError("missing check accepted")
    print("PASS rules")


def rehearse():
    import dev_views as D
    spec = C.frozen()
    assert all(c["root"] in (7622691, 7622692) for c in spec["panels"].values())

    def fake(st, stage):
        d = D.F.ROOT/st/stage
        q, done = D.F.load(st, stage)
        rows = {}
        for row in q:
            for v in row["views"]:
                a = ("ABCDE"[v["slots"].index(2)] if stage == "micro" else "F" if stage == "first" else
                     "ABC"[v["order"].index("Q")])
                rows[v["body"]] = dict(body=v["body"], answer=a, http=200, finish="stop", attempts=1, text_sha256="0"*64)
        assert not done
        D.F.K.write(d, "answers.jsonl", list(rows.values()))
    D.F.ask = fake
    try:
        C.score(spec)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("scored before sealing")
    assert not C.Path("opened.json").exists()
    C.send(spec)
    C.send(spec)
    C.score(spec)
    try:
        C.send(spec)
    except AssertionError:
        print("PASS rehearsal: sealed before opening, no questions after opening")
    else:
        raise AssertionError("questions allowed after opening")


if __name__ == "__main__":
    rules()
    if sys.argv[1:] == ["rehearse"]:
        rehearse()
