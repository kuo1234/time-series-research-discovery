"""v2 synthetic set: ABB (fixture.alternate) and ACA (single illegal edge), 8 configs each.

Each sample: name, x, y(replaced), cut, p, edges, kind, labels{first,replaced,persistent}, e.
"""
import numpy as np
import fixture

STATES = ("ABCD", "DCBA", "BADC")  # legal cycle A -> B -> C -> A


def aca(p, e, noise, seed, control=False, cycles=32):
    off = (1 - e) % 3  # state at e would be B
    states = [(i + off) % 3 for i in range(cycles)]
    if not control:
        states = states[:e] + [2] + [(i + off + 1) % 3 for i in range(e + 1, cycles)]
    lengths = fixture.parts(p)
    blocks = [np.concatenate([fixture.segment(k, lengths[k]) for k in map("ABCD".index, STATES[s])])
              for s in states]
    x = np.concatenate(blocks) + np.random.default_rng(seed).normal(0, noise, cycles * p)
    return x, np.arange(0, cycles * p + 1, p), states


def configs():
    for i in range(8):
        p, noise = (120, 240)[i % 2], (.03, .06)[i // 4]
        yield i, p, noise, (i // 2) % 2


def samples():
    for i, p, noise, late in configs():
        cut = 12 * p
        for kind in ("abb", "nab", "aca", "nabc"):
            if kind in ("abb", "nab"):
                e = (20, 22)[late]
                s = fixture.generate("alternate", period=p, cycles=32, event_cycle=e, noise=noise,
                                     seed=i, control=kind == "nab")
                x, edges = s.x, s.boundaries
                last = e + 1  # B->B into e and into e+1
            else:
                e = (20, 23)[late]
                x, edges, _ = aca(p, e, noise, i, control=kind == "nabc")
                last = e
            labels = {}
            if kind in ("abb", "aca"):
                for name, (a, b) in dict(first=(edges[e], edges[e] + 1), replaced=(edges[e], edges[e + 1]),
                                         persistent=(edges[e], edges[last + 1])).items():
                    y = np.zeros(len(x), bool)
                    y[a:b] = True
                    labels[name] = y
            y = labels.get("replaced", np.zeros(len(x), bool))
            yield f"{kind}_{i}", x, y, cut, p, edges, kind, labels, e


if __name__ == "__main__":
    # Single illegal edge: only the incoming edge of cycle e leaves the legal successor relation.
    for i, p, noise, late in configs():
        e = (20, 23)[late]
        _, edges, st = aca(p, e, noise, i)
        bad = [k for k in range(1, 32) if st[k] != (st[k - 1] + 1) % 3]
        assert bad == [e] and st[e] == 2 and st[e - 1] == 0 and st[e + 1] == 0, (i, bad)
        _, _, normal = aca(p, e, noise, i, control=True)
        assert all(normal[k] == (normal[k - 1] + 1) % 3 for k in range(1, 32))
    names = [s[0] for s in samples()]
    assert len(names) == 32 and len(set(names)) == 32
    print("ACA single-edge checks passed")
