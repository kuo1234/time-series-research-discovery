"""hb2 單元測試（CPU、小規模）。python3 test_hb2.py"""
import hashlib
import numpy as np

import hb2_gen as H
import hb2_geom as G
import hb2_run as R


def _cal():
    be = R.ProxyBackend()
    cal, info = R.build_cal(be, True, n_base=3)
    return be, cal, info


def test_seed_streams_independent():
    a = H.rng("proto", 5).integers(1 << 30)
    H.rng("mc", 5).integers(10)               # 其他用途的抽樣不影響
    b = H.rng("proto", 5).integers(1 << 30)
    assert a == b
    assert H.rng("proto", 5).integers(1 << 30) != H.rng("proto", 6).integers(1 << 30)


def test_pair_properties(cal, cfg):
    for part in ("idtest", "heldout"):
        for i in range(6):
            sp = H.draw_pair(i, part, cfg, cal)
            pw = H.pair_windows(sp, cfg, cal)
            assert np.array_equal(pw[0]["xq"], pw[1]["xq"]), "query 必須逐位元相同"
            assert H.img_hash(H.render(pw[0]["xq"])) == H.img_hash(H.render(pw[1]["xq"]))
            assert pw[0]["copy"].sum() == pw[1]["copy"].sum() == sp["mc"], "副本數必須相同"
            assert np.array_equal(pw[0]["copy"], pw[1]["copy"]), "副本位置必須相同"
            for lab in (0, 1):
                for j in np.where(pw[lab]["copy"])[0]:
                    assert np.array_equal(pw[lab]["wins"][j], pw[lab]["xq"])
            sp2 = H.draw_pair(i, part, cfg, cal)
            assert all(np.array_equal(a, b) for a, b in zip(pw[1]["wins"], H.pair_windows(sp2, cfg, cal)[1]["wins"])), "決定性"
    fam_ho = H.FAMILIES["heldout"]["mc"]
    assert set(fam_ho).isdisjoint(H.FAMILIES["train"]["mc"]), "副本數留出值不得與訓練值重疊"


def test_scalar_null():
    T = H.templates("train", True)
    for v in H.TYPE:
        after = np.array(T["_info"][v]["first_order_scalar_effect_after"])
        assert np.abs(after).max() < 1e-6, after


def test_pcw_stream_equals_direct():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 225, 24)).astype(np.float32) @ rng.normal(size=(24, 24)).astype(np.float32)
    acc = G.PCWAccum(); acc.add(Z[:15]); acc.add(Z[15:])
    st = acc.state()
    mine = G.apply_pcw(Z, st)
    z = Z.astype(np.float64)
    zc = (z - z.mean(0, keepdims=True)).reshape(-1, 24)
    mu = zc.mean(0); Xc = zc - mu
    C = Xc.T @ Xc / len(Xc); C = 0.9 * C + 0.1 * np.trace(C) / 24 * np.eye(24)
    w, V = np.linalg.eigh(C)
    ref = ((zc - mu) @ (V @ np.diag(w ** -0.5) @ V.T)).reshape(z.shape)
    assert np.abs(mine - ref).max() / np.abs(ref).max() < 1e-4


def test_geometry_copy_and_greedy():
    rng = np.random.default_rng(1)
    Eq = G.unit(rng.normal(size=(225, 16)).astype(np.float32))
    Ep = G.unit(rng.normal(size=(22, 225, 16)).astype(np.float32))
    Ep[4] = Eq
    m, arg = G.geometry(Eq, Ep)
    assert np.abs(m[:, 4]).max() < 1e-6
    sel = G.greedy_select(m[0])
    st = H.STARTS[sel]
    assert all(abs(a - b) >= 240 for i, a in enumerate(st) for b in st[:i]) and len(sel) <= 6


if __name__ == "__main__":
    test_seed_streams_independent()
    test_scalar_null()
    test_pcw_stream_equals_direct()
    test_geometry_copy_and_greedy()
    be, cal, info = _cal()
    for design in ("naive", "alpha"):
        test_pair_properties(cal, H.Cfg(d0=0.02, f=0.75, design=design, alpha_adj=0.8))
    print("all hb2 tests passed")
