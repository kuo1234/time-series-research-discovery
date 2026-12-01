"""tea_figure.py -- fig_tea_mechanism.png from results/phase1 summaries.  usage: python tea_figure.py <results_dir>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ARMS = (("LMP_OEWK", "LMP (OEWK)"), ("LMP_M0", "LMP (M0)"), ("BASE_P", "P only"), ("TILE_P", "TILE"))
REG = ("H1", "H2", "H3")
XL = ("8–60", "60–120", "120–240")


def main():
    r = Path(sys.argv[1])
    s = pd.read_csv(r / "phase1" / "summary_all.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for arm, lab in ARMS:
        def get(an, q, reg):
            x = s[(s.arm == arm) & (s.analysis == an) & (s.quantity == q) & (s.region == reg)]
            return float(x["mean"].iloc[0]) if len(x) else float("nan")
        ax[0].plot(XL + ("FAR",), [get("A", "tot", g) for g in REG + ("FAR",)], "o-", label=lab)
        ax[1].plot(XL, [get("B2", "DiD_OEWK", g) for g in REG], "o-", label=lab)
        bins = ("d8-32", "d32-64", "d64-128", "d128-240")
        ax[2].plot(bins, [get("P", "dv_E", b) for b in bins], "o-", label=f"{lab} E")
        ax[2].plot(bins, [get("P", "dv_NE", b) for b in bins], "x--", color=ax[2].lines[-1].get_color(), label=f"{lab} NE")
    ax[0].set_title("(a) halo: s_c − s_c⁻ (N0 IQR units)")
    ax[1].set_title("(b) in-window context DiD (E vs NE views)")
    ax[2].set_title("(c) per-view v_c − v_c⁻, E (solid) vs NE (dashed)")
    for a in ax:
        a.axhline(0, color="k", lw=0.5)
        a.set_xlabel("distance to strong event (pts)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(r / "fig_tea_mechanism.png", dpi=130)


if __name__ == "__main__":
    main()
