"""Offline adversarial mapping and rendering tests."""
import tempfile
from pathlib import Path
import numpy as np
import second as S


def main():
    t = dict(W=60,j=2,how="outbox",center="D",verdict="D")
    b = [120,240,123]
    assert S.choose([dict(t,how="fallback")],b) is None
    assert S.choose([dict(t,center="S")],b) is None
    assert S.choose([dict(t,j=3)],b) is None
    assert S.choose([dict(t,micro=128)],b)[1]==128
    assert S.choose([t,dict(t,micro="MULTIPLE")],b)[0]["micro"]=="MULTIPLE"
    S.F.K.B4.CFG["prompts"].update(S.PROMPTS)
    z = np.random.default_rng(123).random(1200)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        d = Path(tmp)
        (d/"png").mkdir()
        q = dict(box=b,j=2,anchor=127,refs=[480,900],key="d2-test")
        coarse = S.render(d,z,q)
        a,c = coarse["views"]
        assert S.decode(coarse,{a["body"]:"SAME_BIN",c["body"]:c["letters"][1]})==1
        assert S.decode(coarse,{a["body"]:"UNSURE",c["body"]:"ONE_ONLY"})=="split"
        for i in range(12):
            assert S.decode(coarse,{v["body"]:v["letters"][i] for v in coarse["views"]})==i
            micro = S.render(d,z,q,i)
            for j in range(5):
                x = 120+i*5+j
                got = S.decode(micro,{v["body"]:v["letters"][j] for v in micro["views"]})
                assert got==("invalid_position" if x in (123,127) else x)
        micro["box"] = [120,175,123]
        assert S.decode(micro,{v["body"]:v["letters"][0] for v in micro["views"]})=="invalid_position"
    print("PASS 12 sections, 60 samples, refusals, anchor and parent gates")


if __name__=="__main__":
    main()
