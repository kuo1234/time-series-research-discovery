from fixture import pair, KINDS


def cases():
    for k in KINDS:
        for i in range(8 if k=="swap" else 4):
            cfg = dict(period=[120,240][i%2], phase=[0,13,17,42][i//2],
                       amplitude=[1.,.8,1.,.8][i//2], seed=200+i,
                       noise=[.03,.15,.3,.45][i//2])
            yield k, i, cfg, pair(k, **cfg)


def key(k, i, control):
    family = k if not control or k=="jitter" else (
        k+"_normal" if k in ("seam","alternate") else "normal")
    return f"{family}_{i}"
