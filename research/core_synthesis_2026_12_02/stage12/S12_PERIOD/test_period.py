import numpy as np
from period import peak, windows, switches


def synthetic():
    t = np.arange(4800)
    x = np.sin(2*np.pi*t/96) + np.random.default_rng(17).normal(0, .05, len(t))
    p, a = peak(x + t*.02, 10, 1000)
    assert p == 96 and a > .9
    assert windows(p, a) == (True, 96, 192)
    assert windows(50, .3) == (True, None, 250)
    assert windows(80, .29) == (False, None, None)
    assert peak(np.ones(50), 10, 16) == (None, None)
    assert not switches(x, 2000, 96)
    assert switches(np.r_[x, np.sin(2*np.pi*t/120)], len(x), 96)


if __name__ == "__main__":
    synthetic()
