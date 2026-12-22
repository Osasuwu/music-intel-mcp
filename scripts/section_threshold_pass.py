"""The yardstick question of #312 on the stored tracks of the section probe.

Read-only over ``<data_root>/section_probe/offline/*.npz`` (one array per file
is read, nothing is downloaded or written). It prints aggregates only: no
title, id, artist or per-track flag.

    python scripts/section_threshold_pass.py <data_root>
    python scripts/section_threshold_pass.py --synthetic [mix|song]

``--synthetic`` runs the same code on the tracks of
``section_threshold_benchmark.py``, whose answer is known, for comparison.

The sources of the splices are cut into two halves without a common track:
``choose`` and ``check``. The candidate is picked on the first; the second only
confirms it. What the numbers are expected to show, written down before the run:

- D (median distance between two random tracks) moves by less than 10 % between
  samples of 300 tracks and all of them, while R moves by more;
- with D, near-neighbour splices are flagged at most 10 % of the time and
  splices 1.3 D apart or more at least 80 %, on ``check``;
- D flags at most a tenth of what R flags, or a tenth of all tracks. More than
  that says that songs of this library differ inside as much as random tracks
  do, and then the yardstick is not the problem.

Outcome on 1,284 stored tracks, 2026-12-22 (R 1.5875, D 1.64 R): the first is
met (0.2 %, R 12 %). The second failed: near-neighbour splices 2.6 %, splices
1.3 D apart or more 71 % (55 of 77). The third is met by its second half only:
38 tracks flagged, a tenth of all is 128 and a tenth of R's flags 34. The owner
adopted D with the miss on record (#312).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import section_threshold_benchmark as bench  # sets the thread limits first

from music_intel_mcp import section_probe as sp

SEED = 312
KINDS = ("returns", "lasting change", "intro or outro")


def load(root: Path) -> list[np.ndarray]:
    """The hop-128 patches of every stored track, at track-RMS gain."""
    paths = sorted((root / "section_probe" / "offline").glob("*.npz"))
    tracks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            tracks.append(data["mode__track_rms"][0::2].astype(np.float32))
    return tracks


def synthetic(story: str) -> list[np.ndarray]:
    rng = np.random.default_rng(bench.SEEDS["calibration"])
    means = np.zeros((1284, bench.DIMS))
    means[:, : bench.TRACK_DIMS] = bench.track_means(1284, rng)
    stories = ["turn" if story == "mix" and i % 10 == 0 else "song" for i in range(1284)]
    tracks = [bench.make_track(rng, s)[0] for s in stories]
    return [m + t - t.mean(axis=0) for m, t in zip(means, tracks, strict=True)]


def kind(patches: np.ndarray, correlation: float) -> tuple[str, float]:
    """What a track's largest gap looks like. Every section is given to the
    nearer of the two farthest ones. One switch along the track is a lasting
    change, or an intro or outro when the shorter side has at most 3 blocks
    (~30 s); more switches mean that a part returns. Also the share of the track
    on the smaller side."""
    blocks = sp._block_means(patches)
    edges = sp._cut_sections(blocks, correlation)
    means, _, lengths = sp._section_residuals(blocks, edges)
    d = bench.distances(means)
    a, b = np.unravel_index(int(d.argmax()), d.shape)
    side = d[:, a] > d[:, b]
    small = min(sum(k for k, s in zip(lengths, side, strict=True) if s == v) for v in (0, 1))
    switches = int((np.diff(side.astype(int)) != 0).sum())
    name = KINDS[0] if switches > 1 else KINDS[2] if small <= 3 else KINDS[1]
    return name, small / len(blocks)


def deciles(values: np.ndarray) -> np.ndarray:
    return np.percentile(values, (10, 25, 50, 75, 90)).round(2)


def pct(hits: float, total: float) -> str:
    return f"{100 * hits / total:.1f} % ({int(hits)}/{int(total)})" if total else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--synthetic", choices=("mix", "song"))
    a = ap.parse_args()
    if (a.root is None) == (a.synthetic is None):
        ap.error("give a data root or --synthetic")
    x = synthetic(a.synthetic) if a.synthetic else load(a.root)
    x = [t for t in x if len(t) >= 20]
    n = len(x)
    if n < 300:
        sys.exit(f"{n} stored tracks with two segments or more; need 300")
    rng = np.random.default_rng(SEED)
    means = np.stack([t.mean(axis=0, dtype=np.float64) for t in x])
    c = sp.block_correlation(x)
    dist = bench.distances(means)
    y = bench.yardsticks(means)

    print(f"tracks {n}, block correlation {c:.3f}")
    print(f"R {y['R']:.4f}, D {y['D']:.4f} = {y['D'] / y['R']:.2f} R")
    spread = np.percentile(dist[np.triu_indices(n, 1)], (1, 10, 25, 50, 75, 90)) / y["R"]
    print("distance between two random tracks / R, p1 p10 p25 p50 p75 p90:", spread.round(2))
    draws = [bench.yardsticks(means[rng.choice(n, 300, replace=False)]) for _ in range(20)]
    small = {k: float(np.mean([d[k] for d in draws])) for k in y}
    print(f"samples of 300: R x {small['R'] / y['R']:.3f}, D x {small['D'] / y['D']:.3f}")
    gaps = np.array([bench._gaps(t, c) for t in x]) / y["R"]
    print("largest gap / R, p10 p25 p50 p75 p90:", deciles(gaps[:, 0]))
    print("typical pair / R, the same:          ", deciles(gaps[:, 1]))

    kinds = [kind(t, c) if len(sp._cut_sections(sp._block_means(t), c)) > 2 else None for t in x]
    halves = np.array_split(rng.permutation(n), 2)
    splices = {}
    for label, members in zip(("choose", "check"), halves, strict=True):
        inside = dist[np.ix_(members, members)].copy()
        np.fill_diagonal(inside, np.inf)
        nearest = np.argsort(inside, axis=1)[:, :10]
        pairs = [(m, members[rng.choice(nearest[i])]) for i, m in enumerate(members)]
        for m in members:
            pairs.append((m, rng.choice(members[members != m])))
        splices[label] = [
            (int(i), int(j), np.vstack([x[i][: len(x[i]) // 2], x[j][len(x[j]) // 2 :]]))
            for i, j in pairs
        ]

    for name, yard in y.items():
        share = bench._share(name)
        p = [bench.gap_test(t, yard, c, share)[0] for t in x]
        f = bench.flags(p)
        print(f"\n== {name} = {yard / y['R']:.2f} R ==")
        print(f"flagged {pct(f.sum(), n)}, H3 bar {sp.h3_min_tracks(n)}", end="; ")
        g = bench.flags([bench.gap_test(t, small[name], c, share)[0] for t in x])
        print(f"with the yardstick of 300 tracks {pct(g.sum(), n)}")
        mine = [k for k, hit in zip(kinds, f, strict=True) if hit and k]
        count = Counter(k[0] for k in mine)
        print("kind of the flagged:", ", ".join(f"{k} {pct(count[k], len(mine))}" for k in KINDS))
        if mine:
            print(f"smaller side, median share of the track: {np.median([k[1] for k in mine]):.2f}")
        for w in bench.WINDOWS:
            rows = [t[bench.window_rows(len(t), w)] for t in x]
            kept = np.array(
                [len(t) > 0 and bench.gap_test(t, yard, c, share)[1] > yard for t in rows]
            )
            print(f"{w:6} keeps {pct(kept[f].sum(), f.sum())} of the flagged", end=", ")
            print(f"{pct(kept[~f].sum(), (~f).sum())} of the others")
        for label, made in splices.items():
            ps = [bench.gap_test(t, yard, c, share)[0] for _, _, t in made]
            hit = bench.flags(p + ps)[n:]
            half = len(made) // 2
            calm = np.array([not f[i] and not f[j] for i, j, _ in made])
            near = np.arange(len(made)) < half
            apart = np.array([dist[i, j] / yard for i, j, _ in made])
            far = ~near & (apart >= 1.3)
            middle = ~near & (apart >= 1.0) & (apart < 1.3)
            print(
                f"splices, {label}: "
                f"near neighbours {pct(hit[near & calm].sum(), (near & calm).sum())}"
                f", 1-1.3 yardsticks apart {pct(hit[middle].sum(), middle.sum())}"
                f", 1.3 and more {pct(hit[far].sum(), far.sum())}"
            )


if __name__ == "__main__":
    main()
