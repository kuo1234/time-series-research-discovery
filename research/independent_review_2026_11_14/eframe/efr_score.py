"""E-FRAME GPU scorer (EFRAME_PROTOCOL.md). LABEL-FREE. Reuses the sealed E-READ functions (extract / scale_scores / readouts)
unchanged on the re-rendered images of one variant. Features scored: FINAL and B6 (the incumbent and the frozen E-READ local
view); memory M0 and OEWK; the full 2x2x2 readout grid; ORIG. No parity gate against saved vectors is possible (new images).
Usage: python efr_score.py <RUN> <RENDER_OUT> <VARIANT> <OUT> <manifest.csv> [SMOKE]"""
import json, pathlib, sys, time
import numpy as np, pandas as pd, torch
RUN, ROUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); VAR = sys.argv[3]; OUT = pathlib.Path(sys.argv[4]).resolve(); MANCSV = pathlib.Path(sys.argv[5]).resolve()
SMOKE = len(sys.argv) > 6; HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(MANCSV)]; import eread_score as es
FE = ["FINAL", "B6"]
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(MANCSV)
    if SMOKE: M = pd.concat([M[M.benchmark == b].sort_values("series").head(2) for b in ("A3", "NAB_Art", "A1")])
    model = es.ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=es.DEV).eval().model; sd = OUT / "scores"; enc = 0; gate = {}
    for q, r in enumerate(M.itertuples()):
        imgs = np.load(ROUT / "img" / VAR / r.benchmark / f"{r.series}.npy").astype(np.float32) / 255.0; n = imgs.shape[0]; assert n == r.n_win
        with torch.no_grad():
            feats = es.extract(model, imgs, gate if q < 3 else None); enc += n; vec = {}
            for fk in FE:
                sc, Am = es.scale_scores(feats[fk])
                for mk in es.MEMS:
                    for k, v in es.readouts(sc[mk], Am, n).items(): vec[f"{fk}|{mk}|{k}"] = v
                if fk == "FINAL": vec["ORIG"] = es.readouts(sc["M0"], {k: es.orig_member(a) for k, a in Am.items()}, n, scales=["LMP"])["LMP|TOP25|MEAN"]
            del feats
        assert all(np.isfinite(v).all() for v in vec.values()), r.series
        (sd / r.benchmark).mkdir(parents=True, exist_ok=True); np.savez(sd / r.benchmark / f"{r.series}.npz", **{k: v.astype(np.float32) for k, v in vec.items()})
        if q % 50 == 0: print(q, r.benchmark, r.series, n, flush=True)
    summ = {"status": "DONE", "variant": VAR, "series": len(M), "windows": enc, "GA": gate.get("GA"), "GB": gate.get("GB"), "GC": gate.get("GC"), "runner_sha256": es.sha(__file__),
            "eread_score_sha256": es.sha(es.__file__), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps(summ, indent=1)); print("EFR_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
