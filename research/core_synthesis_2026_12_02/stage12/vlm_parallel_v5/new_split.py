"""Fresh synthetic confirmation split: the v2 generator with a new root, 8 bases per family (256 series).

Refuses to run before public/freeze.json exists, and refuses any waveform that repeats a v2 DEV or confirm waveform.
"""
import json, os
from pathlib import Path
import gen_synth as G

W, V2 = Path(os.environ["VWORK"]), Path(os.environ["V2WORK"])
G.ROOTS["confirm"], G.BASES["confirm"], G.R1_BASES["confirm"] = 6235102, 8, ()

if __name__ == "__main__":
    assert (W / "public/freeze.json").exists()
    old = [json.loads((V2 / f"private/synth/{s}/digests.json").read_text()) for s in ("dev", "confirm")]
    p = W / "private/synth/dev/digests.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: sorted(set(old[0][k]) | set(old[1][k])) for k in old[0]}))
    g = G.write(G.build("confirm"), W); print(g["counts"], "shared with v2:", g["shared_with_dev"], g["files"])
