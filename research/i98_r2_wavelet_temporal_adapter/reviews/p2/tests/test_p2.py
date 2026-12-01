"""P2 unit tests (run on kuo: PYTHONPATH = P1 pilot code + reviews/p2/code; I98_CORE_DIR = i96 code_v5)."""
import numpy as np
import torch

import adapter as ad
import p2_lib as L
import p2_heldout as ph

LAB = {"T": 1440, "kind": "anomalous", "events": [{"id": "w0", "cls": "weak", "start": 500, "end": 504},
                                                   {"id": "s0", "cls": "strong", "start": 640, "end": 768}]}


def test_event_sets_disjoint_and_local():
    sets = L.event_index_sets(LAB)
    assert len(sets) == 2
    halo = L.near_mask([(500, 504), (640, 768)], L.HALO)
    for (pos, loc, far), (a, b) in zip(sets, [(500, 504), (640, 768)]):
        assert set(pos) == set(range(a, b))
        assert not halo[loc].any() and not halo[far].any()
        assert not set(loc) & set(far)
        assert (np.minimum(np.abs(loc - a), np.abs(loc - (b - 1))) <= L.LOCAL_R).all()
        assert len(loc) + len(far) == (~halo).sum()


def test_eb_loss_balances_events():
    s = torch.zeros(1440, dtype=torch.float64)
    s[640:768] = 10.0                    # strong perfectly ranked, weak not at all
    s[np.arange(0, 1440, 7)] += torch.rand(len(range(0, 1440, 7)), dtype=torch.float64)
    sets = [tuple(torch.as_tensor(v) for v in t) for t in L.event_index_sets(LAB)]
    l_eb = float(L.eb_rank_loss(s, sets))
    y = torch.zeros(1440, dtype=torch.bool); y[500:504] = True; y[640:768] = True
    halo = torch.as_tensor(L.near_mask([(500, 504), (640, 768)], L.HALO))
    l_p1 = float(ad.rank_loss(s, y, halo))
    assert l_eb > 2 * l_p1               # the unsolved 4-pt weak event weighs half in EB, ~3% in the P1 pair mean


def test_centre_views_and_zero_init_anchor():
    d = torch.randn(21, 225, 896)
    c = L.centre_views(d)
    assert torch.allclose(c.mean(1), torch.zeros(21, 896), atol=1e-5)
    m = ad.Adapter(din=64)
    x = torch.randn(21, 225, 896)
    assert torch.equal(L.centre_views(m.delta(x, torch.zeros(21, 225, 64))), torch.zeros(21, 225, 896))


def test_val_bal_perfect():
    s = np.zeros(1440); s[500:504] = 2; s[640:768] = 1
    assert abs(L.val_bal_series(s, LAB) - 1.0) < 1e-12


def test_heldout_budget_and_seeds():
    ph.check_seeds()
    assert ph.N_IMAGES == 3528
    c = ph.h1_cases() + ph.h2_cases()
    assert len(c) == 168
    assert len({ph.raw_sha(x["x"]) for x in c}) == 168
    assert all(x["base"].split("_")[1].startswith(("202612993", "202612994")) for x in c)
