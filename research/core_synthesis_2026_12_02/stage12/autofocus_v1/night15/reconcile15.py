"""Scoring host only: bind the independent alarm and raw-curve audits to the final receipts."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from native15 import io, ARMS, opened, s


def compare(fixed, measured):
    fields = {"lost":"lost_long","gain":"gain_long",
              "peak_lost":"lost_peak_long","peak_gain":"gain_peak_long"}
    if len(fixed)!=8 or any(measured[fields.get(k,k)]!=v for k,v in fixed.items()):
        raise ValueError("independent event or point count mismatch")


def run(pin, fixed_pin, alarm_pin, curve_pin, report_pin):
    pub,_ = opened(pin)
    fixed = io.read(HERE/"fixed.json",fixed_pin)
    assert fixed["pin"]==pin
    alarms = io.read(HERE/"alarm/private_alarm_receipt.json",alarm_pin)
    assert alarms["pin"]==pub["rank"] and len(alarms["files"])==366
    curves = io.read(HERE/"audit_curves.json",curve_pin)
    assert len(curves)==350 and curves.keys()==fixed["files"].keys()
    report = io.read(HERE/"rank_pub/rank_receipt.json",report_pin)
    assert report["opened"]==pin and report["fixed"]==fixed_pin
    ledger = io.read(HERE/"ledger.json",report["private"])
    assert ledger["pin"]==pin and len(ledger["files"])==4550
    checks = {}
    for k,digests in curves.items():
        alarm = io.read(HERE/f"alarm/private_a/{k}.json",alarms["files"][k])
        assert alarm["book"]==s.BOOK and alarm["pin"]==alarms["pin"]
        assert set(digests)==set(ARMS)
        for arm,h in digests.items():
            for mode in ("Bi","CAP240"):
                compare(fixed["files"][k][f"{mode}/{arm}"],alarm["data"][f"{mode}/0.1/{arm}/M2"])
            path = HERE/f"native/{k}_{arm}.json"
            row = io.read(path,ledger["files"][path.name])
            assert (row["pin"],row["arm"],row["curve"],row["key"])==(pin,arm,h,k)
            independent = HERE/f"native/{k}_{h}.check"
            v = json.loads(independent.read_bytes())
            assert v["pin"]==pin and v["curve"]==h
            assert abs(row["value"]["VUS-PR"]-v["vus"])==row["errors"][0]<=1e-9
            checks[independent.name] = io.sha(independent)
    assert len(checks)==len(list((HERE/"native").glob("*.check")))
    print("CHECKS",len(checks),io.save(HERE/"opt_checks.json",checks))
    print("PASS 4550 curves, 9100 fixed alarms x 8 fields")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run(*sys.argv[1:])
