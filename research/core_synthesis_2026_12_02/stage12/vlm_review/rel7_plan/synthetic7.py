"""T1 synthetic evaluation after sealing replies. Do not import in the blind worker."""
from random import Random
from gate7 import KEYS, parse, vote, need, ENDPOINTS

STATES = ("00", "10", "01", "11")


def check_arms(visible, erased):
    """Both mappings have the same 60 synthetic base keys, each mapping
    state -> {(role,direction): Reply}. The host validates image joins separately.
    """
    need(len(visible) == 60 and set(visible) == set(erased), "unpaired bases")
    out = {}
    diffs = []
    for name, data in (("visible",visible), ("erase",erased)):
        good = dict.fromkeys(STATES,0)
        accepted = dict.fromkeys(STATES,0)
        ok_groups = exact = unsure = invalid = 0
        for key in sorted(visible):
            row = data[key]
            need(set(row)==set(STATES), "missing state")
            correct = all_exact = True
            for state in STATES:
                answers = row[state]
                swap = vote(answers)
                accepted[state] += swap
                labels = {k:parse(answers[k]) for k in KEYS}
                valid = "INVALID" not in labels.values()
                good[state] += valid
                unsure += sum(v=="UNSURE" for v in labels.values())
                invalid += sum(v=="INVALID" for v in labels.values())
                correct &= valid and swap == (state=="10")
                for (role,_), value in labels.items():
                    all_exact &= value == ("DEPARTURE" if state[ENDPOINTS.index(role)]=="1" else "USUAL")
            ok_groups += correct
            exact += all_exact
        out[name] = dict(valid=good, accepted=accepted, groups=ok_groups,
                         exact16=exact, unsure_views=unsure, invalid_views=invalid)
    for key in sorted(visible):
        diffs.append(int(vote(visible[key]["10"]))-int(vote(erased[key]["10"])))
    rng = Random(72019)
    boot = sorted(sum(rng.choices(diffs,k=60)) for _ in range(10000))
    out["paired_delta_ci"] = (boot[249],boot[9749])
    v = out["visible"]
    a = v["accepted"]
    out["pass"] = (all(min(out[arm]["valid"].values())>=57 for arm in ("visible","erase"))
                   and v["groups"]>=36 and a["10"]>=42
                   and max(a[x] for x in ("00","01","11"))<=6
                   and out["erase"]["accepted"]["10"]<=6 and boot[249]>0)
    return out
