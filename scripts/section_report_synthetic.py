"""Write a synthetic section-probe root, to try ``section-probe-report
--windows`` without real tracks (#312).

    python scripts/section_report_synthetic.py <new_dir> [--tracks 1284]
    music-intel section-probe-report --windows --data-dir <new_dir>

The tracks are those of ``section_threshold_benchmark.py`` (nine songs to one
track with a lasting change, fitted to the first pass over the stored tracks).
Each window's own gain is imitated by a small shift common to the window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import section_threshold_benchmark as bench  # sets the thread limits first

from music_intel_mcp.section_probe_offline import (
    WINDOW_VARIANTS,
    ProbeEmbeddings,
    WindowEmbeddings,
    save_probe_track,
    variant_spans,
)

GAIN_SHIFT = 0.1  # length of a window's shift, in kNN radii


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--tracks", type=int, default=1284)
    a = ap.parse_args()
    probe = a.root / "section_probe"
    if a.root.exists():
        raise SystemExit(f"{a.root} exists; give a new directory")
    probe.mkdir(parents=True)
    rng = np.random.default_rng(312)
    means = np.zeros((a.tracks, bench.DIMS))
    means[:, : bench.TRACK_DIMS] = bench.track_means(a.tracks, rng)
    journal = []
    for i, mean in enumerate(means):
        tiles = bench.make_track(rng, "song" if i % 10 else "turn")[0]
        tiles += mean - tiles.mean(axis=0)
        # Half-hop rows lie between their neighbours; only hop 64 reads them.
        rows = np.repeat(tiles, 2, axis=0)[:-1]
        rows[1::2] = (tiles[:-1] + tiles[1:]) / 2
        duration = len(tiles) * bench.PATCH_S
        start = np.arange(len(rows)) * bench.PATCH_S / 2
        windows = {}
        for name in WINDOW_VARIANTS:
            spans = variant_spans(name, duration)
            inside = np.zeros(len(rows), dtype=bool)
            for t0, t1 in spans:
                inside |= (start >= t0 - 1e-9) & (start + bench.PATCH_S <= t1 + 1e-9)
            index = np.flatnonzero(inside)
            shift = GAIN_SHIFT * bench._direction(rng)
            windows[name] = WindowEmbeddings(index, rows[index] + shift, 1.0, spans)
        track_id = f"synthetic:{i}"
        save_probe_track(
            probe / "offline" / f"{i:05}.npz",
            ProbeEmbeddings({"track_rms": rows}, windows, {}, duration),
            {"track_id": track_id, "decoded_duration_s": duration},
        )
        journal.append({"track_id": track_id, "outcome": "ok", "at": "2026-12-22T00:00:00Z"})
    text = "".join(json.dumps(line) + "\n" for line in journal)
    (probe / "offline_journal.jsonl").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
