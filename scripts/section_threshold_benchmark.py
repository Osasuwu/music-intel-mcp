"""Which yardstick should the section-gap test use? (#312, after the first pass
over the stored tracks.)

With the median 10-NN radius R between track means as the yardstick, the test
flagged 338 of 1,284 real tracks. This script compares other yardsticks on
synthetic tracks whose structure is known. The population is fitted to the
aggregates of that pass (``calibration`` prints both side by side); the real
tracks themselves are only on the owner's PC (``section_threshold_pass.py``).

    python scripts/section_threshold_benchmark.py calibration
    python scripts/section_threshold_benchmark.py compare --set choose
    python scripts/section_threshold_benchmark.py compare --set check
    python scripts/section_threshold_benchmark.py readings  # exploratory, added later

Under ``exp run`` each replicate of ``compare`` is a row of the channel ``rows``, written
when it is done (#315).

Written down before ``compare`` was run
---------------------------------------
Candidates (R = median 10-NN radius, D = median distance between two random
tracks of the sample):

- ``R``: as it is; ``1.5R`` and ``2R``: a fixed factor;
- ``D``: "two parts differ as much as two random tracks of the library do";
- ``R, part >= 25 %``: R, but only parts that make up a quarter of the track
  count, so that an intro or a break does not.

A track's true gap is the largest distance between two of its ~20 s stretches
without the noise. A candidate has to pass all of:

1. meaning: at most 10 % of the flagged tracks have a true gap below the
   yardstick;
2. power: at least 80 % of the tracks with a true gap of 1.3 yardsticks or more
   are flagged;
3. sample size: the same tracks judged with the yardstick of a library of 300
   and of 5,000 tracks give flagged shares within a factor of 1.5;
4. H3's bar: a sample of 1,284 without any track above the yardstick has at
   most 5 flags in each of 10 replicates, half the bar of 10;
5. splices: halves of a track and of one of its 10 nearest neighbours are
   flagged at most 10 % of the time when neither source is flagged; halves of
   two tracks 1.3 yardsticks apart or more at least 80 %;
6. windows: of the tracks whose true gap is below the yardstick, A120 keeps at
   most 10 % by its size rule.

``choose`` and ``check`` use different seeds; a candidate is picked on the
first and reported on the second. Criterion 4's 80 % is not a condition here:
it is what the rule measures.

Outcome: no candidate met all six. D met all but the second (it found 20 % of
the tracks with a true gap of 1.3 D or more) and was adopted on 2026-12-22,
after ``section_threshold_pass.py`` was run on the stored tracks (#312).
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import exp_rows  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from music_intel_mcp import section_probe as sp  # noqa: E402
from music_intel_mcp.section_probe_offline import variant_spans  # noqa: E402

PATCH_S = 2.048
DIMS = 96
_SPECTRUM = np.arange(1, DIMS + 1) ** -0.7
_AXES = np.sqrt(_SPECTRUM / _SPECTRUM.sum())
TRACK_DIMS = 14  # with TRACK_SPREAD: random tracks lie 1.7 R apart at 1,284 tracks
TRACK_SPREAD = 0.2
SEEDS = {"calibration": 1, "choose": 20, "check": 40}
WINDOWS = ("A60", "A120", "B60", "C3x20", "C3x30")

REAL_PASS = """real tracks (2026-12-22)
block correlation 0.189
block noise / R      0.481 0.567 0.662 0.785 0.912
raw halves / R       0.344 0.434 0.561 0.717 0.920
sections             2 3 4 6 8
gap / R              0.445 0.924 1.319 1.644 1.989
per 1284: gap > R 906, flagged 338
kept, flagged / others: A60 33/11 A120 86/39 B60 19/8 C3x20 17/4 C3x30 56/16"""


# --------------------------------------------------------------------------
# Synthetic tracks, distances in units of R at 1,284 tracks
# --------------------------------------------------------------------------


def _direction(rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(DIMS) * _AXES


def _blocks_per_track(rng: np.random.Generator) -> int:
    u = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    return round(float(np.interp(rng.random(), u, [5, 8.8, 13, 17, 21, 25, 34])))


def make_track(rng: np.random.Generator, story: str = "song") -> tuple[np.ndarray, np.ndarray]:
    """(patches, the same without noise): 2-3 kinds of section that return
    (verse, chorus), a slow drift, sometimes a different intro or outro, AR(1)
    noise. The constants were fitted by hand to REAL_PASS. The other stories
    are for ``readings``: noise alone, a different intro and outro only, one
    lasting change; ``readings`` also mixes one track in ten with a lasting
    change into the songs."""
    n = _blocks_per_track(rng) * 5 + int(rng.integers(5))
    path = np.zeros((n, DIMS))
    if story == "song":
        _add_song(path, rng)
    elif story == "turn":
        path[int(n * rng.uniform(0.25, 0.75)) :] += (
            _direction(rng) * 1.3 * math.exp(rng.normal(0, 0.3))
        )
    if story in ("song", "edges"):
        for edge in ("intro", "outro"):
            if rng.random() < (0.3 if story == "song" else 0.7):
                length = int(rng.integers(6, 16))
                where = slice(0, length) if edge == "intro" else slice(n - length, n)
                path[where] += _direction(rng) * 1.1 * math.exp(rng.normal(0, 0.3))
    return path + _noise(n, rng), path


def _add_song(path: np.ndarray, rng: np.random.Generator) -> None:
    n = len(path)
    kinds = int(rng.integers(2, 4))
    size = 1.2 * math.exp(rng.normal(0, 0.3)) / math.sqrt(2)
    palette = np.stack([_direction(rng) for _ in range(kinds)]) * size
    i, last = 0, -1
    while i < n:
        kind = int(rng.integers(kinds))
        kind = (kind + 1) % kinds if kind == last else kind
        length = int(rng.integers(8, 21))
        path[i : i + length] = palette[kind]
        i, last = i + length, kind
    position = (np.arange(n) + 0.5) / n - 0.5
    path += position[:, None] * _direction(rng) * 0.45 * math.exp(rng.normal(0, 0.4))


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    rho = float(np.clip(rng.normal(0.33, 0.25), 0, 0.95))
    lag = np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    sigma = 0.55 * math.exp(rng.normal(0, 0.24)) / math.sqrt((rho**lag).sum() / 25)
    e = rng.standard_t(5, size=(n, DIMS)) * math.sqrt(3 / 5)
    noise = np.empty_like(e)
    noise[0] = e[0]
    for t in range(1, n):
        noise[t] = rho * noise[t - 1] + math.sqrt(1 - rho**2) * e[t]
    return noise * _AXES * sigma


def track_means(n: int, rng: np.random.Generator) -> np.ndarray:
    """Track means whose 10-NN radius is 1 at 1,284 tracks."""
    x = rng.standard_normal((n, TRACK_DIMS)) * np.exp(rng.normal(0, TRACK_SPREAD, (n, 1)))
    return x / _RADIUS_1284


_ref = np.random.default_rng(312)
_RADIUS_1284 = 1.0
_RADIUS_1284 = sp.median_knn_radius(track_means(1284, _ref))


def distances(means: np.ndarray) -> np.ndarray:
    sq = (means**2).sum(axis=1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * means @ means.T, 0))


def yardsticks(means: np.ndarray) -> dict[str, float]:
    r = sp.median_knn_radius(means)
    middle = sp.median_track_distance(means)
    return {"R": r, "1.5R": 1.5 * r, "2R": 2 * r, "D": middle, "R, part >= 25 %": r}


def true_gap(path: np.ndarray, min_share: float = 0.0) -> float:
    """Largest distance between two stretches of 2 blocks (or min_share of the
    track, if longer), noise-free."""
    length = max(10, math.ceil(min_share * len(path)))
    total = np.vstack([np.zeros(DIMS), path.cumsum(axis=0)])
    starts = np.arange(0, len(path) - length + 1, 2)
    return float(distances((total[starts + length] - total[starts]) / length).max())


# --------------------------------------------------------------------------
# The test, with a shortest part
# --------------------------------------------------------------------------


def gap_test(
    patches: np.ndarray, yardstick: float, correlation: float, min_share: float = 0.0
) -> tuple[float, float]:
    """(p, gap) of ``section_gap_test``; with ``min_share`` only parts that long
    are compared, after sections closer than the yardstick were pooled."""
    if min_share == 0:
        t = sp.section_gap_test(patches, yardstick=yardstick, correlation=correlation)
        return (1.0, 0.0) if t is None else (t.p_value, t.gap)
    blocks = sp._block_means(patches)
    if blocks is None:
        return 1.0, 0.0
    edges = sp._cut_sections(blocks, correlation)
    if len(edges) == 2:
        return 1.0, 0.0
    means, residuals, lengths = sp._section_residuals(blocks, edges)
    terms = [sp._section_noise_terms(k, correlation) for k in lengths]
    freedom = sum(x[0] for x in terms)
    gram = residuals @ residuals.T
    noise = float(np.trace(gram)) / freedom
    noise_sq = float((gram**2).sum()) / freedom**2
    parts = [(m, x[2], k) for m, x, k in zip(means, terms, lengths, strict=True)]

    def gap_sq(a, b) -> float:
        return float(((a[0] - b[0]) ** 2).sum()) - noise * (a[1] + b[1])

    def compare(parts) -> tuple[float, float]:
        long = [x for x in parts if x[2] >= min_share * len(blocks)]
        pairs = list(combinations(long, 2))
        p, gap = 1.0, 0.0
        for a, b in pairs:
            g = gap_sq(a, b)
            gap = max(gap, g)
            if g <= yardstick**2:
                continue
            spread, diff = a[1] + b[1], a[0] - b[0]
            along = float(((residuals @ diff) ** 2).sum()) / freedom / float(diff @ diff)
            error = math.sqrt(4 * yardstick**2 * along * spread + 2 * noise_sq * spread**2)
            p = min(p, len(pairs) * float(norm.sf((g - yardstick**2) / error)))
        return p, math.sqrt(max(0.0, gap))

    p1, gap1 = compare(parts)
    while len(parts) > 1:
        a, b = min(combinations(range(len(parts)), 2), key=lambda k: gap_sq(*(parts[i] for i in k)))
        if gap_sq(parts[a], parts[b]) > yardstick**2:
            break
        (ma, va, la), (mb, vb, lb) = parts[a], parts[b]
        n = la + lb
        parts[a] = ((la * ma + lb * mb) / n, (la**2 * va + lb**2 * vb) / n**2, n)
        del parts[b]
    p2, gap2 = compare(parts)
    return min(1.0, 2 * min(p1, p2)), max(gap1, gap2)


def window_rows(n: int, name: str) -> np.ndarray:
    start = np.arange(n) * PATCH_S
    inside = np.zeros(n, dtype=bool)
    for a, b in variant_spans(name, n * PATCH_S):
        inside |= (start >= a - 1e-9) & (start + PATCH_S <= b + 1e-9)
    return np.flatnonzero(inside)


def flags(p: list[float]) -> np.ndarray:
    found = sp.benjamini_hochberg({i: x for i, x in enumerate(p)})
    return np.array([i in found for i in range(len(p))])


def _share(candidate: str) -> float:
    return 0.25 if "part" in candidate else 0.0


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


def calibration() -> None:
    rng = np.random.default_rng(SEEDS["calibration"])
    tracks = [make_track(rng) for _ in range(1284)]
    x = [t[0] for t in tracks]
    c = sp.block_correlation(x)
    tests = [sp.section_gap_test(t, yardstick=1.0, correlation=c) for t in x]
    flagged = flags([t.p_value for t in tests])

    def q(v) -> str:
        return " ".join(f"{a:.3f}" for a in np.percentile(v, (10, 25, 50, 75, 90)))

    steps = [(np.diff(sp._block_means(t), axis=0) ** 2).sum(axis=1) for t in x]
    halves = [np.linalg.norm(t[: len(t) // 2].mean(0) - t[len(t) // 2 :].mean(0)) for t in x]
    print(REAL_PASS)
    print(f"\nsynthetic tracks\nblock correlation {c:.3f}")
    print("block noise / R     ", q([math.sqrt(np.median(s) / 2 / (1 - c)) for s in steps]))
    print("raw halves / R      ", q(halves))
    print("sections            ", q([len(t.edges) - 1 for t in tests]))
    print("gap / R             ", q([t.gap for t in tests]))
    print("true gap / R        ", q([true_gap(t[1]) for t in tracks]))
    print(f"gap > R {sum(t.gap > 1 for t in tests)}, flagged {flagged.sum()}")
    for name in WINDOWS:
        kept = [gap_test(t[window_rows(len(t), name)], 1.0, c)[1] > 1 for t in x]
        k = np.array(kept)
        print(f"{name} {100 * k[flagged].mean():.0f}/{100 * k[~flagged].mean():.0f}", end=" ")
    print()


def readings() -> None:
    """Which story reproduces the real pass? Exploratory, after ``compare``."""
    print("story | halves | gap  | typical pair | flagged by R, by D | kept of those flagged by R")
    print("real  | 0.56   | 1.32 |      | 338       | A120 86 C3x30 56")
    middle = yardsticks(track_means(1284, np.random.default_rng(0)))["D"]
    for story in ("noise", "edges", "turn", "song", "mix"):
        rng = np.random.default_rng(SEEDS["calibration"])
        x = [
            make_track(rng, "turn" if story == "mix" and i % 10 == 0 else "song")[0]
            if story in ("song", "mix")
            else make_track(rng, story)[0]
            for i in range(1284)
        ]
        c = sp.block_correlation(x)
        f = flags([gap_test(t, 1.0, c)[0] for t in x])
        halves = [np.linalg.norm(t[: len(t) // 2].mean(0) - t[len(t) // 2 :].mean(0)) for t in x]
        kept = {}
        for w in ("A120", "C3x30"):
            k = np.array([gap_test(t[window_rows(len(t), w)], 1.0, c)[1] > 1 for t in x])
            kept[w] = f"{100 * k[f].mean():.0f}" if f.any() else "n/a"
        by_middle = flags([gap_test(t, middle, c)[0] for t in x]).sum()
        gap, typical = np.median([_gaps(t, c) for t in x], axis=0)
        print(
            f"{story:5} | {np.median(halves):.2f}   | {gap:.2f} | {typical:.2f} "
            f"| {f.sum():3} {by_middle:3}  | A120 {kept['A120']} C3x30 {kept['C3x30']}"
        )


def _gaps(patches: np.ndarray, correlation: float) -> tuple[float, float]:
    """The largest noise-corrected distance between two sections, and the root
    mean square over all pairs of sections."""
    blocks = sp._block_means(patches)
    edges = sp._cut_sections(blocks, correlation)
    if len(edges) == 2:
        return 0.0, 0.0
    means, residuals, lengths = sp._section_residuals(blocks, edges)
    terms = [sp._section_noise_terms(k, correlation) for k in lengths]
    noise = float((residuals**2).sum()) / sum(x[0] for x in terms)
    sq = [
        float(((means[i] - means[j]) ** 2).sum()) - noise * (terms[i][2] + terms[j][2])
        for i, j in combinations(range(len(means)), 2)
    ]
    return math.sqrt(max(0.0, *sq)), math.sqrt(max(0.0, sum(sq) / len(sq)))


def _replicate(seed: tuple[int, int]) -> dict[str, dict[str, tuple[float, float]]]:
    """One sample of 1,284 tracks: per candidate, counts as (hits, out of)."""
    rng = np.random.default_rng(seed)
    n = 1284
    means = track_means(n, rng)
    made = [make_track(rng) for _ in range(n)]
    x = [t[0] for t in made]
    c = sp.block_correlation(x)
    dist = distances(means)
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1)[:, :10]
    small = {k: v for k, v in yardsticks(track_means(300, rng)).items()}
    large = {k: v for k, v in yardsticks(track_means(5000, rng)).items()}

    def splice(i: int, j: int) -> np.ndarray:
        a, b = x[i], x[j]
        pad = np.zeros(DIMS)
        pad[:TRACK_DIMS] = means[j] - means[i]
        return np.vstack([a[: len(a) // 2] - a.mean(0), b[len(b) // 2 :] - b.mean(0) + pad])

    hosts = rng.integers(n, size=200)
    near = [(int(i), int(rng.choice(order[i]))) for i in hosts]
    far = [(int(i), int(j)) for i, j in rng.integers(n, size=(400, 2)) if i != j]
    near_x = [splice(*p) for p in near]
    far_x = [splice(*p) for p in far]

    out: dict[str, dict[str, tuple[float, float]]] = {}
    for name, y in yardsticks(means).items():
        share = _share(name)
        truth = np.array([true_gap(t[1], share) for t in made]) / y
        tests = [gap_test(t, y, c, share) for t in x]
        p = [t[0] for t in tests]
        f = flags(p)
        r: dict[str, tuple[float, float]] = {"flagged": (f.sum(), n)}
        r["1 flagged below yardstick"] = (f[truth <= 1].sum(), f.sum())
        r["2 found at 1.3 and more"] = (f[truth >= 1.3].sum(), (truth >= 1.3).sum())
        for label, other in (("300", small), ("5000", large)):
            g = flags([gap_test(t, other[name], c, share)[0] for t in x])
            r[f"3 flagged, library of {label}"] = (g.sum(), n)
        quiet = np.flatnonzero(truth <= 1)
        if len(quiet) >= 20:  # refill the sample with the tracks below the yardstick
            r["4 flags with none above"] = (
                flags([p[i] for i in rng.choice(quiet, n)]).sum() if len(quiet) < n else 0,
                n,
            )
        ps = [gap_test(t, y, c, share)[0] for t in near_x + far_x]
        fs = flags(p + ps)[n:]
        calm = np.array([not f[i] and not f[j] for i, j in near])
        r["5 near splices flagged"] = (fs[: len(near)][calm].sum(), calm.sum())
        apart = np.array([dist[i, j] >= 1.3 * y for i, j in far])
        r["5 far splices found"] = (fs[len(near) :][apart].sum(), apart.sum())
        for w in WINDOWS:
            rows = [t[window_rows(len(t), w)] for t in x]
            kept = np.array([len(t) > 0 and gap_test(t, y, c, share)[1] > y for t in rows])
            r[f"kept {w}, flagged"] = (kept[f].sum(), f.sum())
            r[f"6 kept {w}, true gap below"] = (kept[truth <= 1].sum(), (truth <= 1).sum())
        out[name] = r
    return out


def compare(which: str, replicates: int, workers: int) -> None:
    seeds = [(SEEDS[which], i) for i in range(replicates)]
    with exp_rows.open_rows("rows") as emit, ProcessPoolExecutor(workers) as pool:
        runs = list(exp_rows.map_rows(pool, _replicate, seeds, emit))
    print(f"set {which}: {replicates} samples of 1,284 synthetic tracks, percent (min-max count)")
    names = list(runs[0])
    print(f"{'':34}" + "".join(f"{n:>24}" for n in names))
    for row in runs[0][names[0]]:
        cells = []
        for name in names:
            v = [r[name][row] for r in runs if row in r[name]]
            hits, total = sum(a for a, _ in v), sum(b for _, b in v)
            pct = f"{100 * hits / total:.1f}" if total else "n/a"
            cells.append(f"{pct} ({min(a for a, _ in v)}-{max(a for a, _ in v)})" if v else "n/a")
        print(f"{row:34}" + "".join(f"{c:>24}" for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibration")
    sub.add_parser("readings")
    c = sub.add_parser("compare")
    c.add_argument("--set", choices=("choose", "check"), required=True)
    c.add_argument("--replicates", type=int, default=10)
    c.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    if a.cmd == "calibration":
        calibration()
    elif a.cmd == "readings":
        readings()
    else:
        compare(a.set, a.replicates, a.workers)


if __name__ == "__main__":
    main()
