"""Use only SHA-verified E1 token caches after a complete zero-error replay."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

import replay as v


def prefix(i):
    return np.arange(0, int(v.aliases[i]["train_end"])-239, 60)


def donors(i, original, variant):
    rng = np.random.default_rng(20271217 + variant)
    ids, starts, tokens = [], [], []
    for item in original:
        group = item["group"]
        assert group != v.aliases[i]["group"]
        k = len(item["selected_starts"])
        candidates = sorted(j for j, a in v.aliases.items() if a["group"] == group
                            and a["input_sha256"] != v.aliases[i]["input_sha256"]
                            and len(prefix(j)) >= k)
        n = len(candidates)
        j = [item["id"], candidates[-1], candidates[n//2], candidates[min(1,n-1)]][variant]
        assert j in candidates
        s = (np.sort(rng.choice(prefix(j), k, replace=False)) if variant
             else np.array(item["selected_starts"]))
        assert np.isin(s, prefix(j)).all()
        ids.extend([j]*k)
        starts.extend(s)
        if variant:
            tokens.append(load(j)[s//60])
    assert len(ids) == 16
    return np.array(ids), np.array(starts), np.concatenate(tokens) if variant else None


def load(i):
    path = v.ROOT / (records[i]["target_token_sha256"] + ".npy")
    return np.load(path, mmap_mode="r")


def measure(features, ref, center):
    # All 16 references legal for every test query. Use S7 patch distances.
    hits, distances, scores, cos = [], [], [], []
    b0 = v.visual.b0
    if center:
        mu = normalize(torch.as_tensor(features[16:32], device="cuda").double().mean(0), dim=-1)
    for lo in range(32, len(features), 64):
        q = np.arange(lo, min(lo+64, len(features)))
        d = b0.patch_distance_matrix(features, ref, query_ids=q, query_batch=16,
                                     ref_batch=128, device="cuda")
        near, index = torch.as_tensor(d, device="cuda").topk(5, largest=False)
        grid = near.cumsum(-1)[:, :, -1]/5
        scores.append(grid.cpu().numpy().mean(1, dtype=np.float64))
        hits.append(index.byte().cpu().numpy())
        distances.append(near.cpu().numpy())
        if center:
            x = torch.as_tensor(features[lo:lo+64], device="cuda").double()
            cos.append((normalize(x, dim=-1)*mu).sum(-1).mean(1).cpu().numpy())
    y = np.concatenate(scores)
    return dict(y=y, index=np.concatenate(hits), distance=np.concatenate(distances),
                cos=np.concatenate(cos) if center else np.full(len(y), np.nan))


def paired(y, over):
    pos, neg = y[over], np.sort(y[~over])
    left, right = neg.searchsorted(pos), neg.searchsorted(pos, "right")
    return dict(auc=float((left+right).mean()/(2*len(neg))), ties=int((right-left).sum()),
                delta=float(pos.mean()-neg.mean()))


def calibration(z, p, own, over, inside):
    out = []
    gap = abs(p[:, None]-own).min(1)
    for code in ("SS", "SC", "CS", "CC"):
        key = v.arm(*code)
        x, y = z[key+"_prefix"], z[key+"_test"]
        for limit in (0, 1, 240):
            kept = x[(gap >= limit) & np.isfinite(x)]
            row = dict(arm=code, gap=limit, n=len(kept))
            if len(kept):
                alarm = y > np.quantile(kept, .99)
                row.update(hit=int(alarm[inside].any()), fp=int(alarm[~over].sum()),
                           normal=int((~over).sum()))
            out.append(row)
    return out


def analyze(gate):
    i = gate["id"]
    d = v.ROOT / v.entries[i]["record_sha256"]
    path = d / "summary.json"
    fingerprint = v.o.file_sha(Path(__file__))
    if path.exists():
        saved = json.loads(path.read_text())
        assert saved["code"] == fingerprint and saved["sha"] == v.o.file_sha(d/"windows.npz")
        return saved
    rec, z = v.source(i)
    a, b = [int(v.aliases[i][k]) for k in ("a", "b")]
    s = z["test_query_start"]
    over, inside = (s < b) & (s+239 >= a), (s+239 >= a) & (s+239 < b)
    p = prefix(i)
    own = np.sort(np.random.default_rng(20271217).choice(p, 16, replace=False))
    tok = load(i)
    self_bank, queries = tok[own//60], tok[s[0]//60:]
    assert s[0]-own.max() >= 240 and len(queries) == len(s)
    arrays = dict(self_start=own, target=i, start=s, over=over, inside=inside)
    result = dict(id=i, code=fingerprint, cal=calibration(z, p, own, over, inside), cells=[])
    for variant, bank in enumerate(("v3", "A", "B", "C")):
        ids, starts, cross = donors(i, rec["donors_by_requested_K"]["16"], variant)
        if not variant:
            cross = np.load(d/"cross.npy")
            assert v.o.array_sha(cross) == gate["cross"]
        arrays[bank+"_id"], arrays[bank+"_start"] = ids, starts
        raw = np.concatenate([self_bank, cross, queries])
        for mode in ("L2", "pos", "PCW"):
            for c, fit in (("S", self_bank), ("C", cross)):
                if mode == "L2" and c == "C":
                    features = raw
                elif mode == "pos":
                    features = raw - fit.mean(0, dtype=np.float64).astype("f4")
                elif mode == "PCW":
                    features = v.visual.prefix_pcw(np.concatenate([fit, raw]), 16,
                                                  v.ROOT/"transform.npy", "cuda")[16:]
                else:
                    features = raw
                for r, ref in (("S", np.arange(16)), ("C", np.arange(16,32))):
                    code = c+r
                    key = f"{bank}_{mode}_{code}"
                    # Only C-self gives a meaningful centered external centroid.
                    reuse = f"{bank}_{mode}_S{r}" if mode == "L2" and c == "C" else None
                    if bank != "v3" and r == "S" and (mode == "L2" or c == "S"):
                        reuse = f"v3_{mode}_SS"
                    if reuse:
                        arrays[key+"_reuse"] = reuse
                        y = arrays[reuse+"_y"]
                    else:
                        data = measure(features, ref, r == "C" and (c == "S" or mode == "L2"))
                        arrays.update({key+"_"+k: val for k, val in data.items()})
                        y = data["y"]
                    assert np.isfinite(y).all()
                    row = dict(bank=bank, mode=mode, arm=code, **paired(y, over))
                    if r == "C" and c == "S":
                        cos = arrays[key+"_cos"]
                        row["cos_delta"] = float(cos[over].mean()-cos[~over].mean())
                    if not variant and mode == "PCW":
                        err = abs(y-z[v.arm(c,r)+"_test"]).max()
                        assert err < 1e-6, (i, code, err)
                        row["rounding"] = float(err)
                    result["cells"].append(row)
                del features
        del raw
    np.savez(d/"windows.npz", **arrays)
    result["sha"] = v.o.file_sha(d/"windows.npz")
    path.write_text(json.dumps(result, allow_nan=False))
    return result


if __name__ == "__main__":
    gate = json.loads(Path("gate.json").read_text())
    assert len(gate) == 109 and {r["id"] for r in gate} == set(v.aliases)
    records = {}
    for g in gate:
        i = g["id"]
        assert g["code"] == v.o.file_sha(Path(v.__file__))
        assert all(n > 0 and e == 0 for n, e in g["tests"].values())
        records[i] = v.source(i)[0]
        assert v.o.array_sha(load(i)) == records[i]["target_token_sha256"]
    output = []
    for g in gate:
        if len(g["tests"]) == 4:
            output.append(analyze(g))
            print(len(output), g["id"])
    assert len(output) == 106
    Path("summary.json").write_text(json.dumps(output, allow_nan=False))
