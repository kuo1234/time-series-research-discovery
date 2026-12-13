"""Frozen training prefix, shared state assignments and explicit pre-observation routing."""

import itertools

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

W = 16
SEED = 119
SHUFFLES = 8
ARMS = [
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "history_only",
    "surprise_only",
    "persist",
    "marginal",
    "global_knn",
    "transition_alone",
]
ALL = ARMS + [f"shuffle{i}" for i in range(SHUFFLES)]


def features(x):
    """One vector per COMPLETE non-overlapping window. Time runs along axis 0."""
    a = np.asarray(x[: len(x) // W * W], dtype=float).reshape(-1, W)
    diff = np.diff(a, axis=1)
    return np.column_stack(
        (
            a.mean(1),
            a.std(1),
            a.min(1),
            a.max(1),
            a[:, -1] - a[:, 0],
            np.abs(diff).mean(1),
            diff.std(1),
            np.sqrt((a * a).mean(1)),
        )
    )


def transition(states, k):
    counts = np.full((k, k), 0.5)
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(1, keepdims=True)


def ages(states):
    starts = np.r_[True, states[1:] != states[:-1]]
    return (
        np.arange(len(states))
        + 1
        - np.maximum.accumulate(np.where(starts, np.arange(len(states)), 0))
    )


def duration_table(states, k):
    # Prefix and final runs may be censored. Use only completed internal runs.
    boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(states)), len(states)]
    return [
        np.sort([r - l for l, r in itertools.pairwise(boundaries[1:-1]) if states[l] == j])
        for j in range(k)
    ]


def standardize(train, floor):
    center = train.mean(0)
    sd = train.std(0)
    typical = np.median(sd[sd > 1e-10]) if np.any(sd > 1e-10) else 1
    return center, np.maximum(sd, max(floor, 0.05 * typical))


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def rolling(z, history=32):
    # No data on the first step of a new batch: fall back to global moments.
    prefix = np.pad(z, ((history, 0), (0, 0)), constant_values=np.nan)
    view = np.lib.stride_tricks.sliding_window_view(prefix, history, axis=0)[1 : len(z)]
    mu = np.vstack([np.zeros(z.shape[1]), np.nanmean(view, axis=2)])
    sd = np.vstack([np.ones(z.shape[1]), np.nanstd(view, axis=2)])
    return rms((z - mu) / np.maximum(0.25, sd))


def knn(d):
    k = min(3, d.shape[1])
    return np.partition(d, k - 1, axis=1)[:, :k].mean(1)


class Bank:
    def __init__(self, train, k, floor=1e-8):
        self.mean, self.scale = standardize(train, floor)
        self.memory = self.normalize(train)
        k = min(k, len(np.unique(self.memory, axis=0)))
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED, algorithm="lloyd").fit(self.memory)
        # All arms use the same observed state, including tie resolution.
        self.centers = km.cluster_centers_
        s = self.infer(self.memory)
        if len(np.unique(s)) != k:
            self.centers = self.centers[np.unique(s)]
            s = self.infer(self.memory)
        self.k = len(self.centers)
        self.s = s
        self.P = transition(s, self.k)
        self.pi = (np.bincount(s, minlength=self.k) + 0.5) / (len(s) + 0.5 * self.k)
        self.dur = duration_table(s, self.k)
        self.shuffled = [
            transition(np.random.default_rng(SEED + i).permutation(s), self.k)
            for i in range(SHUFFLES)
        ]

    def normalize(self, x):
        return (x - self.mean) / self.scale

    def infer(self, z):
        return cdist(z, self.centers).argmin(1)

    def predict(self, x):
        """Use input history for rolling stats. No bank/transition updates.
        When x includes the original training segment, discard that segment.
        """
        z = self.normalize(x)
        s = self.infer(z)
        n = len(s)
        t = np.arange(n)
        prev = np.r_[self.pi.argmax(), s[:-1]]
        dist = cdist(z, self.memory) / np.sqrt(z.shape[1])
        bank = np.empty((n, self.k))
        score2 = np.empty(n)
        tail = np.zeros(n)
        age = ages(s)
        for j in range(self.k):
            sel = self.s == j
            bank[:, j] = knn(dist[:, sel])
            own = s == j
            ref = self.memory[sel]
            score2[own] = rms((z[own] - ref.mean(0)) / np.maximum(0.25, ref.std(0)))
            lengths = self.dur[j]
            if len(lengths):
                support = len(lengths) - np.searchsorted(lengths, age[own], side="left")
                tail[own] = -np.log((1 + support) / (1 + len(lengths)))

        def route(P):
            prior = P[prev].copy()
            prior[0] = self.pi
            expect = prior.argmax(1)
            surprise = -np.log(prior[t, s])
            return expect, surprise

        pick, surprise = route(self.P)
        # Common log1p distance and fixed surprise weights. No label tuning.
        bank = np.log1p(bank)
        b3 = bank[t, s]
        b4r = bank[t, pick]
        b4 = b4r + 0.25 * surprise
        scores = [
            np.log1p(rms(z)),
            np.log1p(rolling(z)),
            np.log1p(score2),
            b3,
            b4,
            b4 + 0.25 * tail,
            b4r,
            b3 + 0.25 * surprise,
            bank[t, prev],
            bank[:, self.pi.argmax()] - 0.25 * np.log(self.pi[s]),
            np.log1p(knn(dist)),
            surprise,
        ]
        for P in self.shuffled:
            other, penalty = route(P)
            scores.append(bank[t, other] + 0.25 * penalty)
        y = np.column_stack(scores)
        assert y.shape == (n, len(ALL)) and np.isfinite(y).all()
        return {
            "score": y,
            "observed": s,
            "expected": pick,
            "previous": prev,
            "age": age,
            "marginal": np.full(n, self.pi.argmax(), dtype=int),
            "surprise": surprise,
            "tail": tail,
        }


def partition(x, k=4):
    fit, cut = len(x) // 3, len(x) // 2
    assert fit >= 12 and cut - fit >= 4
    model = Bank(x[:fit], k)
    a = model.predict(x)
    q = thresholds(a["score"][fit:cut])
    return {
        **{key: v[cut:] for key, v in a.items()},
        "q": q,
        "cut": cut,
        "fit": fit,
        "k": model.k,
    }


def thresholds(cal):
    return np.quantile(cal, 0.95, axis=0, method="higher")
