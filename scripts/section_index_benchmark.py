"""Synthetic benchmark of the within-track heterogeneity index (#312).

Research prototype, not wired into the engine. It compares, on tracks whose
structure is known, the index on ``main`` (split-point statistic, block
permutation, kNN-radius gate; ``section_probe.py``) with two candidates:

- **neighbour**: the same permutation test and gate on another statistic, the
  sum of squared differences between neighbouring blocks, which also sees
  sections that come back (A-B-A-B);
- **section gap**: cut the track into sections, remove the noise bias from the
  distances between them, and test "the largest gap is at most the kNN radius"
  directly, with an error bar that allows for autocorrelated blocks.

Method and results: ``docs/research/section-heterogeneity-index-2026-12-22.md``.
Every distance is in units of the median 10-NN radius between tracks (r = 1).

    python scripts/section_index_benchmark.py floor
    python scripts/section_index_benchmark.py patterns [--tracks 300]
    python scripts/section_index_benchmark.py population [--replicates 4]
    python scripts/section_index_benchmark.py windows [--replicates 4]

Added after the pre-registered run, exploratory (section gap only):

    python scripts/section_index_benchmark.py counts --replicates 20 --seed 101
    python scripts/section_index_benchmark.py sensitivity
    python scripts/section_index_benchmark.py blocks  # main's statistic, longer blocks

Under ``exp run`` each grid entry of a pool run is a row of the channel ``rows``, written
when it is done (#315).
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import exp_rows  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from music_intel_mcp.section_probe_offline import variant_spans  # noqa: E402

PATCH_S = 2.048
BLOCK_PATCHES = 5  # ~10 s
SEGMENT_BLOCKS = 2  # ~20 s
RADIUS = 1.0
Q = 0.05

# --------------------------------------------------------------------------
# The index on main at ab0d14f, copied so that the baseline stays what was
# measured when ``section_probe.py`` moves on
# --------------------------------------------------------------------------


def _block_means(patches: np.ndarray) -> np.ndarray | None:
    n_blocks = patches.shape[0] // (BLOCK_PATCHES * SEGMENT_BLOCKS) * SEGMENT_BLOCKS
    if n_blocks < 2 * SEGMENT_BLOCKS:
        return None
    used = patches[: n_blocks * BLOCK_PATCHES]
    return used.reshape(n_blocks, BLOCK_PATCHES, -1).mean(axis=1)


def _max_segment_distance(blocks: np.ndarray) -> np.ndarray:
    *lead, n_blocks, dims = blocks.shape
    segments = blocks.reshape(*lead, n_blocks // SEGMENT_BLOCKS, SEGMENT_BLOCKS, dims)
    segments = segments.mean(axis=-2)
    diff = segments[..., :, None, :] - segments[..., None, :, :]
    return np.sqrt((diff**2).sum(axis=-1)).max(axis=(-2, -1))


# --------------------------------------------------------------------------
# Synthetic tracks
# --------------------------------------------------------------------------

DIMS = 96
_SPECTRUM = np.arange(1, DIMS + 1) ** -0.7
_SPECTRUM = _SPECTRUM / _SPECTRUM.sum()
_SONG = "IVCVCBCCO"  # labels of a verse-chorus song; sections of ~23 s on average


def _direction(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIMS) * np.sqrt(_SPECTRUM)
    return v / np.linalg.norm(v)


def _palette(k: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """k section means whose largest pairwise distance is theta."""
    v = np.stack([_direction(rng) for _ in range(k)])
    return v * theta / np.linalg.norm(v[:, None] - v[None], axis=-1).max()


def mean_path(pattern: str, n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """The noise-free embedding of each patch, theta = the largest distance
    between two section means."""
    t = (np.arange(n) + 0.5) / n
    j = rng.uniform(-0.05, 0.05)
    ab = _palette(2, theta, rng)
    if pattern == "flat":
        return np.zeros((n, DIMS))
    if pattern == "halves":
        label = (t > 0.5 + j).astype(int)
    elif pattern == "ABA":
        label = ((t > 0.3 + j) & (t < 0.7 + j)).astype(int)
    elif pattern == "ABAB":
        label = np.floor(np.clip(t + j, 0, 0.999) * 4).astype(int) % 2
    elif pattern == "verse":  # two sections in turn, 30 s each
        label = ((np.arange(n) + rng.integers(15)) // 15) % 2
    elif pattern == "break":  # one 30 s section inside a uniform track
        s = int(rng.integers(8, n - 23))
        label = ((np.arange(n) >= s) & (np.arange(n) < s + 15)).astype(int)
    elif pattern == "ABCD":
        return _palette(4, theta, rng)[np.floor(np.clip(t + j, 0, 0.999) * 4).astype(int)]
    elif pattern == "song":  # 7-9 sections of uneven length over 5 labels
        names = _SONG[: int(rng.integers(7, 10))]
        edges = np.cumsum(rng.gamma(9.0, size=len(names)))
        which = np.minimum(np.searchsorted(edges / edges[-1], t), len(names) - 1)
        keys = sorted(set(_SONG))
        return _palette(len(keys), theta, rng)[[keys.index(names[i]) for i in which]]
    elif pattern == "ramp":  # a long build: no boundary at all
        return ab[0] + t[:, None] * (ab[1] - ab[0])
    else:
        raise ValueError(pattern)
    return ab[label]


def make_track(
    pattern: str, theta: float, rho: float, sigma: float, rng: np.random.Generator, n: int = 0
) -> np.ndarray:
    """Patches x dims. Noise: AR(1) over patches with coefficient rho, Student
    t(5) innovations, root-mean-square length sigma (in kNN radii)."""
    n = n or int(np.clip(rng.lognormal(math.log(117), 0.3), 50, 260))  # median 4 min
    e = rng.standard_t(5, size=(n, DIMS)) * math.sqrt(3 / 5)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + math.sqrt(1 - rho**2) * e[i]
    return mean_path(pattern, n, theta, rng) + x * np.sqrt(_SPECTRUM) * sigma


# --------------------------------------------------------------------------
# Permutation indexes: main's split-point statistic, and the neighbour one
# --------------------------------------------------------------------------


def _split_stat(gram: np.ndarray) -> np.ndarray:
    """``section_probe._max_split_point_difference`` from Gram matrices."""
    n = gram.shape[-1]
    k = np.arange(1, n)
    c = np.cumsum(np.cumsum(gram, axis=-1), axis=-2)
    total = c[..., -1, -1][..., None]
    sq = (n * n * c[..., k - 1, k - 1] - 2 * n * k * c[..., k - 1, n - 1] + k * k * total) / (
        k * (n - k)
    ) ** 2
    return np.sqrt(np.maximum(sq * k * (n - k) / n, 0)).max(axis=-1)


def _neighbour_stat(gram: np.ndarray) -> np.ndarray:
    """Minus half the sum of squared neighbour differences, up to a constant."""
    n = gram.shape[-1]
    i = np.arange(n - 1)
    ends = gram[..., 0, 0] + gram[..., n - 1, n - 1]
    return gram[..., i, i + 1].sum(axis=-1) + 0.5 * ends


def permutation_p(blocks: np.ndarray, rng: np.random.Generator, n_perm: int) -> tuple[float, float]:
    """(split-point p, neighbour p) on the same block orders."""
    c = blocks - blocks.mean(axis=0)
    gram = c @ c.T
    n = len(blocks)
    seen = np.zeros(2)
    observed = [_split_stat(gram[None])[0], _neighbour_stat(gram[None])[0]]
    for start in range(0, n_perm, 500):
        size = min(500, n_perm - start)
        o = rng.permuted(np.tile(np.arange(n), (size, 1)), axis=1)
        g = gram[o[:, :, None], o[:, None, :]]
        for m, stat in enumerate((_split_stat, _neighbour_stat)):
            seen[m] += (stat(g) >= observed[m] - 1e-12 * abs(observed[m])).sum()
    p = (1 + seen) / (1 + n_perm)
    return float(p[0]), float(p[1])


# --------------------------------------------------------------------------
# Section-gap index
# --------------------------------------------------------------------------

PENALTY = 2.0
MIN_SECTION_BLOCKS = 2  # a section is at least ~20 s, as in GLOSSARY.md
_PHI_GRID = np.round(np.arange(0, 0.91, 0.05), 2)


def cut_sections(blocks: np.ndarray, phi: float) -> list[int]:
    """Section edges: least within-section scatter plus a penalty per section,
    solved exactly by dynamic programming. The noise level comes from the median
    squared difference of neighbouring blocks, which sections barely move."""
    n = len(blocks)
    c = blocks - blocks.mean(axis=0)
    gram = c @ c.T
    s = np.zeros((n + 1, n + 1))
    s[1:, 1:] = np.cumsum(np.cumsum(gram, 0), 1)
    d = np.r_[0, np.cumsum(np.diag(gram))]
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    scatter = (d[j] - d[i]) - (s[j, j] - 2 * s[i, j] + s[i, i]) / np.maximum(j - i, 1)
    cost = np.where(j - i >= MIN_SECTION_BLOCKS, scatter, np.inf)
    noise = np.median((np.diff(blocks, axis=0) ** 2).sum(axis=1)) / 2 / (1 - phi)
    best = np.full(n + 1, np.inf)
    best[0] = -PENALTY * noise
    back = np.zeros(n + 1, dtype=int)
    for end in range(1, n + 1):
        options = best[:end] + cost[:end, end] + PENALTY * noise
        back[end] = int(options.argmin())
        best[end] = options[back[end]]
    edges = [n]
    while edges[-1] > 0:
        edges.append(int(back[edges[-1]]))
    return edges[::-1]


@cache
def _ar_terms(length: int, phi: float) -> tuple[float, float, float]:
    """For a section of ``length`` blocks with correlation phi^lag: expected
    residual sum of squares, expected lag-1 residual product sum, and the
    variance of the section mean, all per unit block variance."""
    lag = np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
    r = np.where(lag == 0, 1.0, phi ** np.maximum(lag, 1))
    centre = np.eye(length) - 1 / length
    c = centre @ r @ centre
    return float(np.trace(c)), float(np.trace(c, 1)), float(r.sum() / length**2)


def _residuals(blocks: np.ndarray, edges: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    length = np.diff(edges)
    means = np.stack([blocks[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    return means, blocks - np.repeat(means, length, axis=0), length


def pooled_phi(tracks: list[np.ndarray], rounds: int = 4) -> float:
    """Block autocorrelation inside sections: the median over all tracks, so
    one number per sample. A single track of ~22 blocks is too short for its own."""
    phi = 0.0
    for _ in range(rounds):
        estimates = []
        for blocks in tracks:
            edges = cut_sections(blocks, phi)
            _, e, length = _residuals(blocks, edges)
            energy = (e**2).sum()
            if energy == 0:
                continue
            lag1 = sum(
                (e[a + 1 : b] * e[a : b - 1]).sum()
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            )
            expected = [
                sum(_ar_terms(int(k), float(g))[1] for k in length)
                / sum(_ar_terms(int(k), float(g))[0] for k in length)
                for g in _PHI_GRID
            ]
            estimates.append(np.interp(lag1 / energy, expected, _PHI_GRID))
        phi = float(np.median(estimates))
    return phi


def section_gap(blocks: np.ndarray, phi: float, radius: float = RADIUS) -> tuple[float, float, int]:
    """(p-value of "no two parts differ by more than the radius", noise-corrected
    largest gap, number of sections).

    Two tests share the level: between single sections (sees a slow build), and
    between groups of sections closer than the radius (sees sections that come
    back, pooling their repeats)."""
    edges = cut_sections(blocks, phi)
    if len(edges) < 3:
        return 1.0, 0.0, 1
    phi = round(phi, 3)
    means, e, length = _residuals(blocks, edges)
    terms = [_ar_terms(int(k), phi) for k in length]
    dof = sum(x[0] for x in terms)
    gram = e @ e.T
    trace = np.trace(gram) / dof
    trace_sq = (gram**2).sum() / dof**2

    def gap_sq(mi: np.ndarray, vi: float, mj: np.ndarray, vj: float) -> float:
        return float(((mi - mj) ** 2).sum() - trace * (vi + vj))

    def strongest(m: list[np.ndarray], v: list[float]) -> tuple[float, float]:
        pairs = len(m) * (len(m) - 1) / 2
        p, gap = 1.0, 0.0
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                g = gap_sq(m[i], v[i], m[j], v[j])
                if g <= 0:
                    continue
                w = v[i] + v[j]
                diff = m[i] - m[j]
                along = ((e @ diff) ** 2).sum() / dof / (diff @ diff)
                se = math.sqrt(4 * radius**2 * along * w + 2 * trace_sq * w * w)
                p = min(p, float(norm.sf((g - radius**2) / se)) * pairs)
                gap = max(gap, math.sqrt(g))
        return p, gap

    m = list(means)
    v = [x[2] for x in terms]
    p_sections, gap = strongest(m, v)
    size = [float(k) for k in length]
    while len(m) > 1:
        nearest = min(
            (gap_sq(m[i], v[i], m[j], v[j]), i, j)
            for i in range(len(m))
            for j in range(i + 1, len(m))
        )
        g, i, j = nearest
        if g > radius**2:
            break
        a, b = size[i], size[j]
        m[i] = (a * m[i] + b * m[j]) / (a + b)
        v[i] = (a * a * v[i] + b * b * v[j]) / (a + b) ** 2
        size[i] = a + b
        del m[j], v[j], size[j]
    p_groups, _ = strongest(m, v)
    return min(1.0, 2 * min(p_sections, p_groups)), gap, len(length)


# --------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------


def _pool_rows(fn: Callable[[Any], Any], grid: Iterable[Any]) -> Iterator[Any]:
    """Results in grid order, each one a row of the run as soon as it is there."""
    with exp_rows.open_rows("rows") as emit, ProcessPoolExecutor() as pool:
        yield from exp_rows.map_rows(pool, fn, grid, emit)


def wilson(hits: float, n: int) -> str:
    if n == 0:
        return "n/a"
    p, z = hits / n, 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * p:5.1f} % [{100 * max(0, mid - half):.1f}, {100 * min(1, mid + half):.1f}]"


CELLS = [
    ("flat", 0.0), ("song", 0.6), ("halves", 0.6), ("halves", 1.0),
    ("halves", 2.0), ("ABA", 2.0), ("ABAB", 2.0), ("ABCD", 2.0), ("break", 2.0),
    ("verse", 2.0), ("song", 2.0), ("song", 3.0), ("ramp", 2.0), ("ramp", 3.0),
]  # fmt: skip
METHODS = ("segment-distance (#321)", "split-point (main)", "neighbour", "section gap")


def _pattern_cell(args: tuple[float, float, int, int]) -> list[tuple]:
    sigma, rho, n_tracks, seed = args
    rng = np.random.default_rng([seed, int(sigma * 100), int(rho * 100)])
    sample = [make_track(p, t, rho, sigma, rng) for p, t in [("flat", 0), ("song", 0.6)] * 60]
    phi = pooled_phi([_block_means(x) for x in sample])
    rows = []
    for pattern, theta in CELLS:
        hits = np.zeros(4)
        for _ in range(n_tracks):
            b = _block_means(make_track(pattern, theta, rho, sigma, rng))
            gate = float(_max_segment_distance(b)) > RADIUS
            p_split, p_near = permutation_p(b, rng, 1000)
            order = np.stack([rng.permutation(len(b)) for _ in range(200)])
            old = (_max_segment_distance(b[order]) >= _max_segment_distance(b) - 1e-12).sum()
            hits += [
                gate and (1 + old) / 201 <= Q,
                gate and p_split <= Q,
                gate and p_near <= Q,
                section_gap(b, phi)[0] <= Q,
            ]
        rows.append((sigma, rho, phi, pattern, theta, hits, n_tracks))
    return rows


def run_patterns(n_tracks: int, seed: int) -> None:
    grid = [(s, r, n_tracks, seed) for s in (0.7, 1.0, 1.5) for r in (0.0, 0.5, 0.8, 0.9)]
    rows = [row for cell in _pool_rows(_pattern_cell, grid) for row in cell]
    print("Share of tracks flagged, raw p <= 0.05 and each method's own gate, no BH")
    print("sigma rho   phi  pattern theta | " + " | ".join(METHODS))
    for sigma, rho, phi, pattern, theta, hits, n in rows:
        shares = "  ".join(f"{h / n:5.2f}" for h in hits)
        print(f"{sigma:4} {rho:4} {phi:5.2f}  {pattern:7} {theta:3} | {shares}")
    for title, keep in (("rho <= 0.8", lambda r: r <= 0.8), ("rho = 0.9", lambda r: r > 0.8)):
        print(f"\nPooled over sigma, {title}: flagged share with its Wilson 95 % interval")
        for pattern, theta in CELLS:
            sel = [r for r in rows if r[3] == pattern and r[4] == theta and keep(r[1])]
            total = sum(r[6] for r in sel)
            cells = "  ".join(wilson(sum(r[5][m] for r in sel), total) for m in range(4))
            print(f"{pattern:7} {theta:3} | {cells}")


STRONG = ("halves", "ABA", "ABAB", "ABCD", "break", "verse", "song", "ramp")


def make_population(m: int, prevalence: float, rng: np.random.Generator) -> tuple[list, np.ndarray]:
    """m tracks; each has its own noise level and autocorrelation. The strong
    ones differ by 1.5-3 radii, the rest are flat or songs with sections 0.6
    radii apart. Gaps near the radius itself are left out: there either answer
    is right."""
    strong = np.zeros(m, dtype=bool)
    strong[: round(prevalence * m)] = True
    tracks = []
    for i in range(m):
        rho, sigma = rng.uniform(0.3, 0.85), rng.lognormal(0, 0.35)
        if strong[i]:
            pattern, theta = STRONG[i % len(STRONG)], rng.uniform(1.5, 3.0)
        else:
            pattern, theta = ("flat", 0.0) if i % 2 else ("song", 0.6)
        tracks.append(make_track(pattern, theta, rho, sigma, rng))
    return tracks, strong


def _bh(p: list[float]) -> np.ndarray:
    """Benjamini-Hochberg step-up at Q."""
    values = np.asarray(p)
    order = np.argsort(values, kind="stable")
    passed = np.flatnonzero(values[order] <= Q * np.arange(1, len(p) + 1) / len(p))
    keep = np.zeros(len(p), dtype=bool)
    if passed.size:
        keep[order[: passed[-1] + 1]] = True
    return keep


def _population_run(args: tuple[float, int, int]) -> dict:
    prevalence, m, seed = args
    rng = np.random.default_rng([seed, int(prevalence * 1000)])
    tracks, strong = make_population(m, prevalence, rng)
    blocks = [_block_means(x) for x in tracks]
    gate = np.array([float(_max_segment_distance(b)) > RADIUS for b in blocks])
    p2k = np.array([permutation_p(b, rng, 2000) for b in blocks])
    p26k = p2k[:, 0].copy()
    for i in np.flatnonzero(p26k <= 0.01):
        p26k[i] = permutation_p(blocks[i], rng, 26_000)[0]
    phi = pooled_phi(blocks)
    gap = [section_gap(b, phi)[0] for b in blocks]
    flags = {
        "split-point (main), 2,000": _bh(list(p2k[:, 0])) & gate,
        "split-point (main), 26,000": _bh(list(p26k)) & gate,
        "neighbour, 2,000": _bh(list(p2k[:, 1])) & gate,
        "section gap": _bh(gap),
    }
    return {
        "prevalence": prevalence,
        "phi": phi,
        "strong": int(strong.sum()),
        "rest": int((~strong).sum()),
        "flags": {k: (int((f & strong).sum()), int((f & ~strong).sum())) for k, f in flags.items()},
    }


def run_population(replicates: int, seed: int, m: int) -> None:
    grid = [(pv, m, seed + r) for pv in (0.0, 0.01, 0.1) for r in range(replicates)]
    runs = list(_pool_rows(_population_run, grid))
    print(f"{replicates} synthetic samples of {m} tracks each, BH at q = {Q}")
    for prevalence in (0.0, 0.01, 0.1):
        sel = [r for r in runs if r["prevalence"] == prevalence]
        strong, rest = sum(r["strong"] for r in sel), sum(r["rest"] for r in sel)
        phis = ", ".join(f"{r['phi']:.2f}" for r in sel)
        print(f"\nheterogeneous share {prevalence:.0%} ({strong} of {strong + rest}); phi {phis}")
        for name in sel[0]["flags"]:
            hit = sum(r["flags"][name][0] for r in sel)
            false = sum(r["flags"][name][1] for r in sel)
            fdp = f"{false / (hit + false):.0%}" if hit + false else "none flagged"
            print(
                f"  {name:27} found {wilson(hit, strong)} | false-fire {wilson(false, rest)}"
                f" | wrong among flagged {fdp}"
            )


WINDOWS = ("A30", "B30", "L30", "A60", "B60", "C3x20", "C3x30", "A120")


def window_patches(name: str, n: int) -> np.ndarray:
    """Hop-128 patch indices of a window variant, by the offline stage's own
    spans and its rule: a patch belongs when all of its 2.048 s lie inside."""
    start = np.arange(n) * PATCH_S
    inside = np.zeros(n, dtype=bool)
    for a, b in variant_spans(name, n * PATCH_S):
        inside |= (start >= a - 1e-9) & (start + PATCH_S <= b + 1e-9)
    return np.flatnonzero(inside)


def attainable_floor(n_blocks: int) -> float:
    """Smallest p the split-point permutation test can reach on n blocks: only
    orders that keep the two sides of the cut whole tie the observed value."""
    half = n_blocks // 2
    return 2 / math.comb(n_blocks, half)


def run_floor(m: int) -> None:
    print("4-minute track. Floor: smallest split-point p on that many blocks. BH need:")
    print(f"share of the {m} tracks that must sit at the floor before BH at q = {Q} can flag any")
    n_full = int(240 / PATCH_S)
    for name in (*WINDOWS, "full"):
        patches = n_full if name == "full" else len(window_patches(name, n_full))
        n_blocks = patches // 10 * 2
        if n_blocks < 4:
            print(f"  {name:6} {patches:4} patches, {n_blocks:2} blocks: no index")
            continue
        exact = attainable_floor(n_blocks)
        floor = max(exact, 1 / 2001)
        need = floor / Q
        verdict = f"{need:.1%}" if need <= 1 else "impossible"
        print(
            f"  {name:6} {patches:4} patches, {n_blocks:2} blocks: exact floor {exact:.2g}, "
            f"with 2,000 permutations {floor:.2g}; BH need {verdict}"
        )


def _window_run(args: tuple[int, int]) -> dict:
    m, seed = args
    rng = np.random.default_rng([seed, 9])
    tracks, strong = make_population(m, 0.1, rng)
    blocks = [_block_means(x) for x in tracks]
    phi = pooled_phi(blocks)

    def index(bs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gate = np.array([float(_max_segment_distance(b)) > RADIUS for b in bs])
        split = _bh([permutation_p(b, rng, 2000)[0] for b in bs]) & gate
        res = [section_gap(b, phi) for b in bs]
        return split, _bh([r[0] for r in res]), np.array([r[1] > RADIUS for r in res])

    full_split, full_gap, _ = index(blocks)
    out = {"full": (int(full_split.sum()), int(full_gap.sum()))}
    for name in WINDOWS:
        parts = [_block_means(x[window_patches(name, len(x))]) for x in tracks]
        if any(b is None for b in parts):
            out[name] = None
            continue
        split, gap, size = index(parts)
        out[name] = (
            int((split & full_split).sum()),
            int((gap & full_gap).sum()),
            int((size & full_gap).sum()),
            int((size & ~strong).sum()),
            int((~strong).sum()),
        )
    return out


def run_windows(replicates: int, seed: int, m: int) -> None:
    runs = list(_pool_rows(_window_run, [(m, seed + r) for r in range(replicates)]))
    n_split, n_gap = (sum(r["full"][i] for r in runs) for i in (0, 1))
    print(f"{replicates} samples of {m} tracks, 10 % heterogeneous. Retention: share of the")
    print(f"tracks flagged on the full track (split-point {n_split}, section gap {n_gap}) that")
    print("the same index flags on the window; last columns: largest corrected gap > radius")
    print("window | split-point (main) | section gap | gap size only | size only, false-fire")
    for name in WINDOWS:
        if any(r[name] is None for r in runs):
            print(f"{name:6} | no index: fewer than two 20 s segments")
            continue
        s = [sum(r[name][i] for r in runs) for i in range(5)]
        print(
            f"{name:6} | {wilson(s[0], n_split)} | {wilson(s[1], n_gap)} | "
            f"{wilson(s[2], n_gap)} | {wilson(s[3], s[4])}"
        )


def _count_run(args: tuple[float, int, int]) -> tuple[float, int, int]:
    prevalence, m, seed = args
    rng = np.random.default_rng([seed, 77])
    tracks, strong = make_population(m, prevalence, rng)
    blocks = [_block_means(x) for x in tracks]
    phi = pooled_phi(blocks)
    flags = _bh([section_gap(b, phi)[0] for b in blocks])
    return prevalence, int((flags & strong).sum()), int((flags & ~strong).sum())


def run_counts(replicates: int, seed: int, m: int) -> None:
    """Flagged tracks per sample: what H3's "at least k tracks" bar has to beat."""
    grid = [(pv, m, seed + r) for pv in (0.0, 0.01) for r in range(replicates)]
    runs = list(_pool_rows(_count_run, grid))
    print(f"Section gap, BH at q = {Q}, {replicates} samples of {m} tracks: flagged per sample")
    print("  no heterogeneous track:", sorted(f for pv, _, f in runs if pv == 0))
    some = [(h, f) for pv, h, f in runs if pv > 0]
    print(f"  {round(0.01 * m)} heterogeneous: in all", sorted(h + f for h, f in some))
    print("    real", sorted(h for h, _ in some), "false", sorted(f for _, f in some))


def _sensitivity_run(args: tuple[float, float]) -> tuple[float, float, float, list[float]]:
    global PENALTY
    PENALTY, rho = args
    rng = np.random.default_rng([5, int(rho * 10)])

    def track(pattern: str, theta: float) -> np.ndarray:
        return _block_means(make_track(pattern, theta, rho, 1.0, rng))

    phi = pooled_phi([track(p, t) for p, t in [("flat", 0.0), ("song", 0.6)] * 60])
    cells = [("flat", 0.0), ("song", 0.6), ("halves", 1.0)]
    cells += [(p, 2.0) for p in ("halves", "ABAB", "break", "verse", "song")]
    shares = [
        np.mean([section_gap(track(p, t), phi)[0] <= Q for _ in range(200)]) for p, t in cells
    ]
    return PENALTY, rho, phi, [float(x) for x in shares]


def run_sensitivity() -> None:
    print("Section gap, sigma 1, share flagged at raw p <= 0.05, 200 tracks per cell")
    print("penalty rho  phi | flat 0, song 0.6, halves 1 | halves, ABAB, break, verse, song at 2")
    grid = [(p, r) for p in (1.0, 2.0, 3.0, 4.0) for r in (0.5, 0.8)]
    for penalty, rho, phi, x in _pool_rows(_sensitivity_run, grid):
        a, b = (" ".join(f"{v:.2f}" for v in part) for part in (x[:3], x[3:]))
        print(f"{penalty:5} {rho:5} {phi:.2f} | {a} | {b}")


BLOCK_LENGTHS = (5, 10, 15)  # patches: ~10 s (main), ~20 s, ~30 s


def _block_length_cell(rho: float) -> list[tuple[str, float, list[float]]]:
    rng = np.random.default_rng([6, int(rho * 10)])
    rows = []
    for pattern, theta in [("flat", 0.0), ("song", 0.6), ("halves", 2.0), ("ABAB", 2.0)]:
        hits = np.zeros(len(BLOCK_LENGTHS))
        for _ in range(300):
            x = make_track(pattern, theta, rho, 1.0, rng)
            gate = float(_max_segment_distance(_block_means(x))) > RADIUS
            for i, size in enumerate(BLOCK_LENGTHS):
                n = len(x) // size
                b = x[: n * size].reshape(n, size, -1).mean(axis=1)
                hits[i] += gate and permutation_p(b, rng, 1000)[0] <= Q
        rows.append((pattern, theta, [float(h) / 300 for h in hits]))
    return rows


def run_blocks() -> None:
    print("Split-point test and radius gate, sigma 1, share flagged at raw p <= 0.05, 300 tracks")
    print("rho  pattern theta | blocks of ~10 s (main), ~20 s, ~30 s")
    grid = (0.0, 0.5, 0.8, 0.9)
    for rho, rows in zip(grid, _pool_rows(_block_length_cell, grid), strict=True):
        for pattern, theta, x in rows:
            print(f"{rho:3}  {pattern:7} {theta:3} | " + " ".join(f"{v:.2f}" for v in x))
    for size in BLOCK_LENGTHS:
        n = int(240 / PATCH_S) // size
        need = attainable_floor(n) / Q
        print(f"4-minute track, {n} blocks: floor {attainable_floor(n):.2g}, BH need {need:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runs = ("floor", "patterns", "population", "windows", "counts", "sensitivity", "blocks")
    parser.add_argument("run", choices=runs)
    parser.add_argument("--tracks", type=int, default=300, help="tracks per pattern cell")
    parser.add_argument("--replicates", type=int, default=4, help="synthetic samples")
    parser.add_argument("--sample-size", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()
    if args.run == "floor":
        run_floor(args.sample_size)
    elif args.run == "patterns":
        run_patterns(args.tracks, args.seed)
    elif args.run == "population":
        run_population(args.replicates, args.seed, args.sample_size)
    elif args.run == "windows":
        run_windows(args.replicates, args.seed, args.sample_size)
    elif args.run == "counts":
        run_counts(args.replicates, args.seed, args.sample_size)
    elif args.run == "sensitivity":
        run_sensitivity()
    else:
        run_blocks()


if __name__ == "__main__":
    main()
