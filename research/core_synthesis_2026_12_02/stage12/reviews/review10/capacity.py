"""Deterministic A1 timing sensitivity from published simulation timings."""

import argparse
from pathlib import Path

HOSTS = ("kuo", "lab", "lab2")


def schedule(seconds, batch_hours, wait_after_b1):
    # All 300 scoreable. No label/lock delay, jitter, retry or transfer overhead.
    available = [0, batch_hours + wait_after_b1, batch_hours + wait_after_b1]
    counts = [0, 0, 0]
    times = []
    for b in range(1, 4):
        available = [max(t, batch_hours * b) for t in available]
        for _ in range(100):
            host = available.index(min(available))
            available[host] += seconds[host] / 3600
            counts[host] += 1
        times.append(max(available))
    return times, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stress_md", type=Path)
    args = parser.parse_args()
    lines = args.stress_md.read_text().splitlines()
    seconds = []
    for host in HOSTS:
        fields = (
            next(s for s in lines if s.startswith("|" + host + "|"))
            .strip("|")
            .split("|")
        )
        values = [round(float(v) * 1000) for v in fields[1:]]
        if len(values) != 8 or values[-2] - values[3] != values[-1]:
            raise ValueError("wall minus S7")
        seconds.append(values[-1] / 1000)
    print(
        "s/person",
        seconds,
        "continuous estimate hours",
        round(300 / sum(3600 / v for v in seconds), 4),
    )
    print("batch_hours extra_A6000_wait_hours B1 B2 B3  kuo/lab/lab2")
    for h, wait in ((0, 0), (0, 1), (0, 2), (0, 2.1), (0.625, 0), (2.5, 0), (2.5, 1)):
        times, counts = schedule(seconds, h, wait)
        print(h, wait, *(round(t, 4) for t in times), counts)
