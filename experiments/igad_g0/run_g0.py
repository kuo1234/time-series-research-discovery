"""CPU-only IGAD G0 sampler mechanics. No detector is trained here."""
from __future__ import annotations
import argparse, csv, json, os, time
from pathlib import Path
import numpy as np

try:
    import resource
except ImportError:  # Windows
    resource = None


def fft_batch(x):
    return np.fft.fft(np.asarray(x, dtype=float), axis=1)


def _draw_gaussian(v, rng, shrinkage, ridge, count):
    v = np.asarray(v, float)
    mean = v.mean(axis=0)
    cov = np.atleast_2d(np.cov(v, rowvar=False, ddof=1))
    scale = max(float(np.trace(cov) / cov.shape[0]), 1e-12)
    cov = (1-shrinkage)*cov + shrinkage*np.diag(np.diag(cov)) + np.eye(cov.shape[0])*ridge*scale
    eig = np.linalg.eigvalsh(cov)
    if not np.isfinite(cov).all() or eig.min() < -1e-10:
        raise FloatingPointError("nonfinite or non-PSD covariance")
    return rng.multivariate_normal(mean, cov, size=count), eig, np.linalg.cond(cov), np.linalg.matrix_rank(cov)


def sample_frequency(batch_fft, count, method, rng, shrinkage=.2, ridge=1e-6):
    """Full FFT bins are sampled independently for M0/M1/M2 as in README."""
    f = np.asarray(batch_fft, complex)
    b, length, channels = f.shape
    out = np.empty((count, length, channels), complex)
    eigmins, conditions, ranks = [], [], []
    if method == "M3":
        # One source window per draw; shared phase per positive-frequency bin,
        # mirrored conjugately. This preserves each channel-pair cross-spectrum.
        for n, idx in enumerate(rng.integers(0, b, count)):
            out[n] = f[idx]
            for k in range(1, (length+1)//2):
                partner = (-k) % length
                q = f[idx, k] * np.exp(1j*rng.uniform(-np.pi, np.pi))
                out[n, k] = q
                out[n, partner] = np.conj(q)
    else:
        for k in range(length):
            vals = np.stack((f[:, k, :].real, f[:, k, :].imag), axis=-1).reshape(b, -1)
            if method == "M0":
                mu, sd = vals.mean(0), vals.std(0, ddof=1)
                d = rng.normal(mu, np.maximum(sd, 1e-12), size=(count, 2*channels))
            elif method in ("M1", "M2"):
                d = np.empty((count, 2*channels))
                blocks = [(2*c, 2*c+2) for c in range(channels)] if method == "M1" else [(0, 2*channels)]
                for lo, hi in blocks:
                    draw, eig, cond, rank = _draw_gaussian(vals[:, lo:hi], rng, shrinkage, ridge, count)
                    d[:, lo:hi] = draw
                    eigmins.append(float(eig.min())); conditions.append(float(cond)); ranks.append(int(rank))
            else:
                raise ValueError(f"unknown method {method}")
            pairs = d.reshape(count, channels, 2)
            out[:, k] = pairs[:, :, 0] + 1j*pairs[:, :, 1]
    return out, {"min_cov_eigenvalue": min(eigmins) if eigmins else None,
                 "max_cov_condition": max(conditions) if conditions else None,
                 "min_cov_rank": min(ranks) if ranks else None}


def generate(rng, n, length, channels, mechanism, coupling, lag, phi):
    """AR(1) common latent signal and independent AR(1) innovations, with burn-in."""
    burn = 256
    total = length + burn
    eps = rng.normal(scale=np.sqrt(1-phi**2),size=(n, total, channels+1))
    ar = np.zeros_like(eps)
    for t in range(1, total): ar[:, t] = phi*ar[:, t-1] + eps[:, t]
    latent = ar[:, :, 0]
    noise = ar[:, :, 1:]
    x = np.empty((n, length, channels))
    for c in range(channels):
        shift = c*lag if mechanism == "lagged" else 0
        sig = latent[:, burn-shift:burn-shift+length]
        noi = noise[:, burn:, c]
        x[:, :, c] = coupling*sig + np.sqrt(1-coupling**2)*noi
    return x


def relation_metrics(x, max_lag):
    f = np.fft.rfft(x, axis=1)
    psd = np.mean(np.abs(f)**2, axis=0)[1:-1]
    coh, cross = [], []
    for a in range(x.shape[2]):
        for b in range(a+1, x.shape[2]):
            c = np.mean(f[:,1:-1,a]*np.conj(f[:,1:-1,b]), axis=0)
            cross.extend(c)
            coh.extend(np.abs(c)**2/(psd[:,a]*psd[:,b]+1e-12))
    lags = []
    for a in range(x.shape[2]):
        for b in range(a+1, x.shape[2]):
            for lag in range(-max_lag, max_lag+1):
                u = x[:, max(lag,0):x.shape[1]+min(lag,0), a]
                v = x[:, max(-lag,0):x.shape[1]-max(lag,0), b]
                lags.append(float(np.corrcoef(u.ravel(),v.ravel())[0,1]))
    return {"psd":psd,"cross":np.asarray(cross),"coherence":np.asarray(coh),
            "lags":np.asarray(lags),"energy":float(np.mean(x*x))}


def summarize_relation(y, z, reference, batch, max_lag):
    m = relation_metrics(y, max_lag)
    def relative(a,b):
        return float(np.linalg.norm(a-b)/(np.linalg.norm(b)+1e-12))
    pairs = [np.sqrt(np.mean((y[i]-y[j])**2)) for i in range(len(y)) for j in range(i+1,len(y))]
    full = np.fft.fft(y,axis=1)
    indices = (-np.arange(y.shape[1])) % y.shape[1]
    projected = (z + np.conj(z[:,indices,:]))/2
    return {"psd_discrepancy":relative(m["psd"],reference["psd"]),
            "coherence_discrepancy":relative(m["coherence"],reference["coherence"]),
            "lag_discrepancy":relative(m["lags"],reference["lags"]),
            "cross_spectrum_discrepancy":relative(m["cross"],reference["cross"]),
            "energy_ratio":m["energy"]/reference["energy"],
            "rms_ratio_to_train":float(np.sqrt(m["energy"]/np.mean(batch*batch))),
            "diversity_median_pair_rms":float(np.median(pairs)),
            "projection_residual":float(np.max(np.abs(projected-full))),
            "dc_projection_residual":float(np.max(np.abs(projected[:,0,:]-z[:,0,:].real))),
            "nyquist_projection_residual":float(np.max(np.abs(projected[:,y.shape[1]//2,:]-z[:,y.shape[1]//2,:].real))) if y.shape[1]%2==0 else None,
            "psd_by_channel":json.dumps(np.mean(m["psd"],axis=0).tolist()),
            "lag_vector":json.dumps(m["lags"].tolist()),
            "coherence_vector":json.dumps(m["coherence"].tolist())}


def peak_rss_kb():
    if resource:
        v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(v/1024 if os.name=="nt" else v)
    if os.name=="nt":
        try:
            import ctypes
            from ctypes import wintypes
            class P(ctypes.Structure):
                _fields_=[("cb",wintypes.DWORD),("fault",wintypes.DWORD),
                  ("peak",ctypes.c_size_t),("ws",ctypes.c_size_t),
                  ("quota_peak_paged",ctypes.c_size_t),("quota_paged",ctypes.c_size_t),
                  ("quota_peak_nonpaged",ctypes.c_size_t),("quota_nonpaged",ctypes.c_size_t),
                  ("pagefile",ctypes.c_size_t),("peak_pagefile",ctypes.c_size_t)]
            p=P();p.cb=ctypes.sizeof(p)
            getproc=ctypes.windll.kernel32.GetCurrentProcess
            getproc.restype=wintypes.HANDLE
            getinfo=ctypes.windll.psapi.GetProcessMemoryInfo
            getinfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(P),wintypes.DWORD]
            if not getinfo(getproc(),ctypes.byref(p),p.cb):
                raise ctypes.WinError()
            return p.peak/1024
        except Exception: return None
    return None


def run(protocol, output):
    rows=[]; relation_diagnostics=[]; t0=time.perf_counter(); aliases={"M0_independent":"M0","M1_channel_block":"M1","M2_cross_channel":"M2","M3_shared_phase":"M3"}
    for seed in protocol["seeds"]:
      for mech in protocol["mechanisms"]:
       for coupling in protocol["couplings"]:
        rng=np.random.default_rng(seed)
        train=generate(rng,protocol["train_windows"],protocol["length"],protocol["channels"],mech,coupling,protocol["lag"],protocol["ar_phi"])
        diagnostic=generate(rng,protocol["diagnostic_windows"],protocol["length"],protocol["channels"],mech,coupling,protocol["lag"],protocol["ar_phi"])
        diag_ref=relation_metrics(diagnostic,protocol["max_lag"])
        # Permuting complete windows in channel 1 preserves its marginal samples
        # and per-window spectrum, while severing its relation to other channels.
        corrupted=diagnostic.copy()
        corrupted[:,:,1]=diagnostic[np.roll(np.arange(len(diagnostic)),1),:,1]
        rel_anom=relation_metrics(corrupted,protocol["max_lag"])
        relation_diagnostics.append({"seed":seed,"mechanism":mech,"coupling":coupling,
          "marginal_psd_relative_change":float(np.linalg.norm(rel_anom["psd"]-diag_ref["psd"])/(np.linalg.norm(diag_ref["psd"])+1e-12)),
          "cross_spectrum_relative_change":float(np.linalg.norm(rel_anom["cross"]-diag_ref["cross"])/(np.linalg.norm(diag_ref["cross"])+1e-12)),
          "lag_vector_relative_change":float(np.linalg.norm(rel_anom["lags"]-diag_ref["lags"])/(np.linalg.norm(diag_ref["lags"])+1e-12))})
        for bi in range(protocol["batches_per_condition"]):
         batch=train[bi*protocol["batch_size"]:(bi+1)*protocol["batch_size"]]
         f=fft_batch(batch)
         for mi,name in enumerate(protocol["methods"]):
          start=time.perf_counter(); method=aliases[name]
          local=np.random.default_rng(seed*100000+bi*101+mi)
          z,nd=sample_frequency(f,protocol["samples_per_batch"],method,local,protocol["covariance_shrinkage"],protocol["ridge_relative"])
          sampler_seconds=time.perf_counter()-start
          y=np.fft.ifft(z,axis=1).real
          m=summarize_relation(y,z,diag_ref,batch,protocol["max_lag"])
          m.update(nd)
          rows.append({"seed":seed,"mechanism":mech,"coupling":coupling,"batch":bi,"method":name,"sampler_seconds":sampler_seconds,"total_row_seconds":time.perf_counter()-start,**m})
    output.mkdir(parents=True,exist_ok=True)
    with (output/"results.csv").open("w",newline="",encoding="utf-8") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (output/"diagnostics.json").write_text(json.dumps({"protocol_id":protocol["protocol_id"],"row_count":len(rows),"wall_seconds":time.perf_counter()-t0,"peak_rss_kb":peak_rss_kb(),"anomaly_labels_used_for_fit":False,"relation_anomaly_diagnostic_only":relation_diagnostics},indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser();p.add_argument("--protocol",type=Path,default=Path(__file__).with_name("protocol.json"));p.add_argument("--output",type=Path,default=Path(__file__).parent/"results");a=p.parse_args()
    run(json.loads(a.protocol.read_text(encoding="utf-8")),a.output)
if __name__=="__main__":main()
