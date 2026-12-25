# Multi-user pilot runbook

Operational procedure for the closed pilot described in [`docs/domain/multi-user-pilot.md`](domain/multi-user-pilot.md). This is the node operator's checklist, not product documentation — it exists so onboarding, the day-0 data request, and teardown happen the same way every time, and so a participant's data is never kept around longer than the pilot requires.

Two participant types, per CONTEXT.md:

- **Type A** — has a PC, runs the full local system (`music-intel-desktop`) themselves.
- **Type B** — phone-only, sends a one-shot Extended Streaming History (ESH) export to the node operator and gets a `RootProfile` file back. Everything in this runbook that talks about "the node" or "the operator" is about running the pipeline on a type B participant's behalf.

## Participant onboarding checklist

Run through this before a participant starts (type A) or before importing their export (type B):

- **Windows ≥ 2004.** Per-process WASAPI loopback capture (the mechanism behind `capture-spike` / `capture-loop` / `music-intel-desktop`) needs this build or newer. Check with `winver` or Settings → System → About → "OS build". Below 2004, capture cannot run at all — don't onboard until the participant updates.
- **Desktop Spotify build, not the Microsoft Store package.** The collector's per-process capture has been built and exercised against the Win32 desktop installer only; if the participant has the Store version, have them install the desktop build from [spotify.com](https://www.spotify.com/download/) instead before their capture session.
- **Replay browser ≠ daily browser instance.** Replay (below) runs the Spotify web player in a browser tab. Per-process loopback captures a whole process tree, so a browser process the participant also listens in would mix their listening into the replay capture (and vice versa). With `replay-capture-spotify --launch` (#325) the replay runs in its own profile (`--user-data-dir` under `%LOCALAPPDATA%\music-intel\replay-browser\<browser>`), which is its own root process, so the participant's daily Chrome, Edge or Brave is fine. Without `--launch`, pick a browser binary they don't use daily, or pass that instance's root `--browser-pid`.
- **Native loopback helper, handed over with its SHA-256.** Per-process capture runs through a compiled helper, `native\wasapi_loopback_helper\wasapi_loopback_helper.exe` (decision `b36dfd4b-2548-4d50-8c0b-edeb9d361a3a`). Building it needs the VS2022 C++ Build Tools, so the operator builds it once and hands the exe over; the participant does not build it.

  Operator, in their checkout:

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_wasapi_helper.ps1
  Get-FileHash -Algorithm SHA256 native\wasapi_loopback_helper\wasapi_loopback_helper.exe
  ```

  Record the printed hash in the participant's onboarding notes and send it to the participant together with the exe.

  Participant, in their own checkout: put the exe at `native\wasapi_loopback_helper\wasapi_loopback_helper.exe`, then check it **before** running setup:

  ```powershell
  (Get-FileHash -Algorithm SHA256 native\wasapi_loopback_helper\wasapi_loopback_helper.exe).Hash -eq "<hash from the operator>"
  ```

  `True` → run `scripts\setup_collector.ps1`. It finds the exe and skips the build (#278), so no C++ toolchain is needed. `False` → do not run setup or the exe: delete it and ask the operator for a fresh copy. Setup does not check the hash itself; this comparison is the only check.

  The helper binary is not published from CI (no GitHub Release asset, no workflow artifact) without the operator's explicit consent. Until that consent exists, the hand-over above is the only way a participant gets it.
- **Dedicated replay account.** Replay never runs on the participant's own Spotify account or the operator's personal account — it runs on an account from the owner's family plan, used only for replay (decision `909d28fe-109d-4d5b-9460-86659897a322`). This keeps replay plays out of the participant's own listening history (a shared account would poison their next ESH export with replay events, and would train Spotify's recommender on the wrong signal) and off any account the operator uses personally. **Exception, for now (#325):** the owner's own replay runs on his own account until his family-plan replay account exists (see the ToS section below); replay then yields to his listening, and his ESH export carries replay plays until #329 drops them by the replay ledger.
- **Consent file with grantor.** Before running `automated-playback` against a participant's queue, record consent:

  ```powershell
  music-intel automated-playback-consent --data-dir <root> --grant --grantor "<participant name>"
  ```

  `--grantor` is required by the CLI when granting (it exits 2 without one). The stored consent file carries `{grantor, timestamp, scope}` — `--scope` defaults to `automated-playback`. Revoke at any time with `--revoke`, which stops any running automated-playback session immediately.

  The replay-capture pilot uses `replay-capture-spotify` instead (next item), which accepts only a grant whose scope is exactly `replay-capture`; `automated-playback` accepts only exactly `automated-playback` (#276). Each command needs its own grant.
- **Spotify replay run (#281, #325).** From the checkout, against the participant's data root:

  1. **fpcalc on PATH.** `scripts\setup_collector.ps1` fetches it into `.scratch\tools`; add that directory to `PATH` for the shell that runs the replay.
  2. **Consent for replay:** `music-intel automated-playback-consent --data-dir <root> --grant --grantor "<name>" --scope replay-capture`.
  3. **Spotify login** for the replay account: `music-intel spotify-login --data-dir <root>` (the playback read and modify scopes come with it).
  4. **The queue:** `music-intel replay-queue --data-dir <root>` writes `<root>\replay_queue.jsonl` and prints its coverage.
  5. **Run:** `music-intel replay-capture-spotify --data-dir <root> --account <spotify user id> --launch`. `--launch` reuses or starts the replay browser on its own profile at `open.spotify.com` and waits up to `--device-wait` seconds (default 300) for its web player to appear on the account. On the first run of a fresh profile, log in to the replay account in that window within that time. `--account` is checked against `GET /me` before anything plays; a mismatch plays nothing.
  6. **Silence the replay.** In Windows Settings → System → Sound → Volume mixer, set the replay browser's output device to an endpoint nobody listens to; capture is per-process and does not need it audible. Whether Windows keeps that per-app route across browser restarts is not verified yet: check it after the first restart.
  7. **No other web player on the account.** Close any other `open.spotify.com` tab signed in to the replay account; its device name would match the replay's, and a run that finds two devices of that name exits 3 naming both ids. A tab already open there before the replay browser registers is not caught: the launcher would take its device for the replay's.
  8. **While it runs.** Any playback on the account other than the replay (a phone, the desktop app), and any other media session playing on the PC, pauses the replay; it takes the account back once both have been quiet for `--quiet-resume` seconds (default 30). A track taken over twice in a row is journalled `play_failed` (`takeover_repeated`) and retried once later.
  9. **Stop** with Ctrl+C, or `automated-playback-consent --data-dir <root> --revoke`, which stops the run at its next poll. Restart with `--resume` to skip tracks the replay journal already settles.
- **Old analysis file names (#340).** Once per data root and pool, after updating past #340: stop the collector, copy `audio_analysis/` and `fingerprints/` of the root and of the pool, then run `music-intel migrate-audio-analysis-keys --data-dir <root> --pool-dir <pool>`. It renames files, names the ones it left alone, and prints how many captures were skipped because two tracks shared a file name. A second run renames nothing.
- **Importer skip counts.** Every `import-*` subcommand prints a skip summary when it drops rows (e.g. `import-spotify` reports rows with no track URI; `import-account` reports podcast episodes/audiobooks it can't place). Read that line after every import — a surprisingly high skip count usually means the export directory has the wrong files in it.
- **An import that stops with `error:`.** Exit code 2 and nothing changed on disk: the folder or file is not there, or the export held no rows for data already stored. Check the path, then whether the export's format changed. Pass `--allow-empty` only when dropping the stored rows is the intent.

## Day-0 ESH request

For every type A participant, request their Spotify Extended Streaming History **on day 0** (the day they agree to join), not later — Spotify's export typically takes on the order of weeks to arrive, and the pilot's timeline runs from **export arrival**, not from the day the request was made (decision `87277764-8173-4d87-a283-b5dc85aff76c`). Requesting late is the single easiest way to stall a participant's slice.

- Participant requests their export at <https://www.spotify.com/account/privacy/> → "Extended streaming history" (not the basic one — it lacks per-play context).
- Track the request date per participant; when the export lands, import it immediately:

  ```powershell
  music-intel import-spotify --from <export dir> --data-dir <root>
  ```
- Type B participants send the arrived export straight to the node operator instead of importing it themselves — the operator runs the same `import-spotify` command against the participant's data root on the node.

## Node procedure: derive → deliver → purge

This is the only order the node runs a type B participant's data in (decision `9fbaac14-d67a-40f7-8da8-ec7516710286`). Each step needs the previous one to have completed — there is no re-derivation after purge, because purge deletes the participant's root entirely.

**Pool configuration (#263).** The node keeps one anonymous analysis pool, `data/pool/`, beside the participant roots — never inside one. Every command that opens a participant root resolves it the same way: the `--pool-dir` flag, else `MUSIC_INTEL_POOL_DIR` (the CLI loads it from `.env`; `music-intel-desktop` does not, so set it in the host environment or pass `--pool-dir`), else no pool. A root under `participants/` with no pool is refused (exit 2), so a forgotten flag cannot send analyses into a root that purge will delete. Set it once for the session or pass it on every command:

```powershell
$env:MUSIC_INTEL_POOL_DIR = "data/pool"
```

The commands below spell out `--pool-dir` so they work either way. With a pool, every new analysis goes to the pool, and a track already in it is not decoded again for the next participant.

1. **Derive.** Import the participant's export into a dedicated data root, then derive their `RootProfile`:

   ```powershell
   music-intel import-spotify --from <export dir> --data-dir data/participants/<id> --pool-dir data/pool
   music-intel resolve --data-dir data/participants/<id> --pool-dir data/pool
   music-intel analyze --data-dir data/participants/<id> --pool-dir data/pool --with-audio --with-scene
   ```

   Capture runs between `resolve` and `analyze`, against the same root and pool: `replay-capture-youtube --data-dir data/participants/<id> --pool-dir data/pool` for a Takeout history today, the Spotify replay leg once #262 ships it. `analyze` reads the node-level anonymous pool intersected with this participant's own history only (never the whole pool) and writes the `RootProfile` into `data/participants/<id>/`.
2. **Deliver.** Send the resulting `RootProfile` JSON (and its phone-readable rendering) back to the participant. Confirm delivery before moving on — once purge runs, there is no way to regenerate it without re-importing the export from scratch.
3. **Purge.** Delete the participant's data root:

   ```powershell
   music-intel purge --data-dir data/participants/<id> --pool-dir data/pool
   ```

   It deletes the participant root with `shutil.rmtree` and never touches the node-level pool or shared store; those are anonymous track-level data and are exactly what's meant to persist. Before that it checks, in this order, and refuses with exit 2 on the first that fails:

   | Refusal | Override |
   |---|---|
   | The pool resolves to the root or a directory under it — purging would delete the pool | none, not even `--force`; move the pool out |
   | No `RootProfile` was ever written for the root, i.e. it was never delivered | `--force` — only when the participant withdraws before delivery |
   | The root still holds capture output: analyses or fingerprints (written before the pool existed), the live / replay / stream-decode journals, the replay ledger, or a window-probe journal | `--purge-capture-data` — copy anything worth keeping first; `--force` does not cover this |
   | The delivered profile's timbre coverage is below 80 % of valid plays, or not measured at all | `--accept-low-coverage` |

   `analyze` prints the coverage it wrote as `timbre=` on its `coverage:` line — the share of valid plays whose track has an analysis in the pool or the root at the current embedding version. A profile written before #264 has no timbre coverage and counts as below the floor; re-run `analyze` rather than passing `--accept-low-coverage`. Pass the flag only after reading that number.

Because purge is the end of the line, **do not purge until delivery is confirmed.** "No re-derivation after purge" is not a warning about a bug — it is the design: the participant's personal data exists on the node only for the time it takes to produce their profile.

## Overlap measurement (gates only #265)

The cross-user overlap coefficient decides whether #265 (moving type A analyses into the node pool) is worth building. It gates nothing else: the operator's own replay starts as soon as #262 works, and a friend starts when their export arrives. It is measurable only between the operator and the Spotify participant.

1. The operator exports salted hashes of their tracks with at least 3 valid plays, in two columns (Spotify track id; normalised track name + album artist):

   ```powershell
   music-intel overlap-export --data-dir <operator root> --out overlap-export.json
   ```

2. The operator gives `overlap-export.json` to the friend. The friend runs it against their own history and sends back only the printed numbers:

   ```powershell
   music-intel overlap-compare --data-dir <friend root> --file overlap-export.json
   ```

   For each column it prints the overlap coefficient, both set sizes, the intersection, the denominator min(|A|, |B|), and how many tracks could not be compared on that column.

3. The bar and the column it is judged on are in `docs/domain/multi-user-pilot.md` (the #265 bar): the Spotify-id column decides.

**Consent text (read to the friend before step 2).** What leaves the operator's machine: a file of salted hashes of their tracks played at least 3 times, plus the salt. What leaves the friend's machine: only counts (coefficient, set sizes, intersection, denominator, not-comparable counts), no track, artist, id or play. The salt gives no protection against the friend, who receives it with the file: with the salt they can hash guesses and test whether a given track is in the operator's list. Do not share the file with anyone else.

## Weekly checkpoint

Once participants are active, review the capture journal weekly — one pass over what each active participant's capture/replay session logged that week (successful captures, RMS-gate rejections, re-queues, skip counts from the importer). This is the point to notice a stalled participant (no captures logged, replay queue not advancing) before it costs another week, and to catch schema/import surprises early rather than at delivery time.

## Pre-pilot measurement gate: 120 s vs 30 s capture window

Before any participant starts, compare embeddings from a 120 s capture window against 30 s windows on the **owner's own data** — this is a gate, not a nice-to-have (decision `87277764-8173-4d87-a283-b5dc85aff76c`). The pilot's replay capture contract uses a 120 s window (`min(track duration, 120 s)`) to fit more tracks per hour, but the MTG models were trained on short clips, so a bias check against a 30 s window is due diligence before committing every participant's replay hours to the 120 s setting.

The measurement rides on an ordinary replay session rather than costing dedicated hours: `run_replay_capture` (and so `process_replay_queue`) writes one pair to the probe journal for every accepted capture, with nothing to wire (#276), embedding the *same* accepted PCM buffer a second time, truncated to its first 30 s. Both legs therefore come from one capture — content is held fixed, so the reported distance is a pure window-length effect. The flip side, which the report prints and you must not read past: it contains **no** capture-to-capture variance, so those distances are not a total noise floor.

Run the owner's replay queue, then read the gate back:

```powershell
music-intel window-probe-report --data-dir <owner root>
```

The report prints the per-track cosine-distance distribution (AC1), the adjusted Rand index between timbre derivations from each leg plus each leg's root/cluster and noise counts (AC2), and — below 100 tracks — a loud `under-powered sample` warning, because a thin sample must never read as a passed gate. Pairs are journaled to `<data_root>/window_probe.jsonl`; like every other per-user artifact they stay inside the gitignored data root and are never committed.

Run it on the owner's **permanent** root, never on the synthetic type B root that the node procedure purges. The journal lives in the data root and would be purged with it.

**This report no longer decides the window** (grill 2026-12-05). The 2026-11-03 ARI bands are withdrawn. On 148 tracks the ARI came out at 0.006: HDBSCAN put 94 % of the 30 s leg and 39 % of the 120 s leg into noise, so the two partitions had nothing to agree on. The same pairs gave 95 % rank-1 agreement and 0.83 distance-matrix correlation. The report stays useful as a cheap drift check, but the gate is decided by the section probe below.

### Section probe: the window decision

The section probe (#312) runs in two stages. The offline stage and the offline part of the report are built. The live stage, `--controls`, the variant metrics and the decision rule are not built yet.

- **Offline.** It decodes about 2,000 random tracks from the owner's ≥3-play population. The audio is found on YouTube by artist and title and checked against Spotify's duration.
- **Live.** It captures 100 of those tracks plus about 20 owner-picked controls as **full** tracks on the replay route.

It keeps only patch embeddings, never audio, in `<data_root>/section_probe/`, and computes every window variant and gain mode from them. Design, variants and the decision rule: `docs/domain/multi-user-pilot.md` § *Window gate — decided by the section probe*.

What the operator does:

1. **Pick the controls before the run.** Choose about 20 tracks whose character changes along the track: a genre turn, a fusion section, a long build.
   - Write them as Spotify track ids or links, one per line, and pass the file with `--controls`.
   - The probe queues them itself and reports them apart from the random sample.
   - They test the heterogeneity index. If it flags fewer than half of them, the report says "no conclusion" on track heterogeneity rather than "none found".
2. **Run the offline stage** on the owner's permanent root, about one night of decoding. The report prints the YouTube match rate and every rejected track with its reason.

   ```
   music-intel section-probe-offline [--data-dir <root>] [--sample-size 2000] [--seed 312]
   music-intel section-probe-report [--data-dir <root>]
   ```

   - **What it needs.** `SPOTIFY_CLIENT_ID` and a `spotify-login` on that root, for the track durations. It also needs the Discogs-EffNet model (`DISCOGS_EFFNET_MODEL_PATH`), yt-dlp (`pip install -e ".[stream-decode]"`) and ffmpeg on PATH (Windows: `winget install --id Gyan.FFmpeg -e`, then a new terminal). Without yt-dlp or ffmpeg the command stops before the first track and names what is missing.
   - **Where it refuses.** It refuses a participant root before it reads a token or sends a search.
   - **Stopping and resuming.** It can be stopped at any time. Rerun it with the same `--sample-size` and `--seed` to resume: it skips every track already in `section_probe/offline_journal.jsonl`, except the ones whose duration lookup or YouTube search failed (a network drop, a rate limit) or whose stream ffmpeg could not read, or YouTube held for a bot check. It retries those. YouTube refuses streams in bursts: on the first full run 409 of 2,000 tracks failed that way, and the few tried again a day later decoded. After a run with many `unavailable` tracks, rerun it.
   - **Disk.** It needs about 6 GB for 2,000 tracks.
3. **Run the live stage** on the same root, about 7 replay hours over 1–2 nights. Nothing the probe writes goes to the pool.
4. **Read the report and apply the rule as written.** Before any track is reported as heterogeneous, read the block correlation and the noise next to the kNN radius: with a high correlation, few flags mean a weak test, not uniform music. The report gives three results:
   - **The window.** The cheapest variant that passes, or full-track capture when none does.
   - **Transfer.** Whether that choice transfers to the live route.
   - **Route equivalence.** Whether YouTube is equivalent to replay for filling the pool.

   A departure from the rule needs its reason in the decision log. The thresholds that make a result binding:
   - **The window.** With fewer than 1,000 valid offline tracks the result is preliminary. Below 300 there is no conclusion.
   - **The live checks.** Transfer and route equivalence need at least 80 valid live pairs.
5. **Record the decision in memory** (`~/.claude/projects/<project>/memory/decisions.md`) **before the first participant replays.** Don't ship the 120 s window on an unmeasured assumption.
6. **Then run the commit step.** It writes the probed tracks' chosen variant to the pool, and it needs #313. It writes the live pairs always, and the offline tracks only if YouTube was route-equivalent.

`section_probe/` is capture data: `purge` refuses a root that holds it unless `--purge-capture-data` is passed, like the other capture journals.

## Pre-pilot measurement gate: whole-track vs 30 s stream-decode window

The 120 s-vs-30 s gate above only covers the loopback leg. The YouTube stream-decode leg (#170) is architecturally different: it never captures a fixed window at all, it decodes and embeds the *whole track*. #201 asks the analogous bias question for that leg: does the whole-track embedding disagree with a 30 s truncation the way the loopback windows do? This is a separate gate with its own journal and command — its numbers must never be read together with the loopback leg's (decision `d4f61147-ec4f-4759-a59f-4684b679c881`: exactly two comparison points, whole-track vs 30 s, reusing the same leg-agnostic `window_probe.py` machinery rather than adding a third 120 s point that would blur the two legs' numbers).

The measurement rides passively on an ordinary `replay-capture-youtube` run: `run_stream_decode_capture`/`process_stream_decode_queue` accept the same `on_capture_analyzed` hook as the loopback leg, and `make_window_probe_recorder` reuses the decode's own inference embedding as the whole-track leg — zero extra decode, one extra inference pass over a 30 s truncation.

Run the owner's stream-decode replay queue (the hook is wired in unconditionally), then read the gate back:

```powershell
music-intel replay-capture-youtube --data-dir <owner root>
music-intel stream-decode-window-probe-report --data-dir <owner root>
```

The report prints the same per-track cosine-distance distribution, adjusted Rand index, and `under-powered sample` warning below 100 tracks as the loopback report, but titled and labeled for this leg (`whole-track leg` / `30 s leg`, `#201`) so it can never be mistaken for the loopback leg's numbers. Pairs are journaled separately to `<data_root>/stream_decode_window_probe.jsonl`, gitignored like every other per-user artifact.

Judge the result and record it in memory (`~/.claude/projects/<project>/memory/decisions.md`): whole-track embedding is fine as-is, or the 30 s truncation should replace it for consistency with the loopback leg. If the sample reads unmeasured (fewer than 100 tracks), treat the gate as not yet passed — do not proceed to the full pilot on this leg based on an under-powered sample.

## Spotify ToS exposure: automated playback

Replay drives Spotify playback programmatically through the Web API (`replay-capture-spotify`, and the older `automated-playback`) and records what plays. Both sit close to Spotify's terms on automated use of the service and on recording its content: either can be grounds for suspending the account. This is a known, accepted risk for the pilot, mitigated by:

- **Dedicated accounts for participants** — a participant's replay never runs on their own account (see the onboarding checklist above), so a ToS action against a replay account has no effect on anyone's real listening history or subscription.
- **The owner's own account, for now (#325)** — the owner's replay runs on his own account until a family-plan replay account is set up. He accepts the exposure: a suspension would hit his own subscription and history. **End condition:** once the family-plan replay account exists, his replay moves to it (`--account` takes that account's id) and this exception ends.
- **Real listening wins** — replay pauses while the owner's own listening is detected: another device playing on the account (the account yield, #325) or another media session playing on the PC (the SMTC yield, #280). It is not idle-only: it plays whenever it is started and nothing else is playing.
- **Human pace** — replay advances at roughly real-time (one capture window per track, ~30 tracks/h at the 120 s window), not accelerated or scripted to blast through a queue; it looks like a slow, ordinary listening session, not a scraper.

If a replay account gets flagged or restricted despite this, the mitigation is procedural, not technical: stop replay for that account (`automated-playback-consent --revoke` makes a running `replay-capture-spotify` stop at its next poll) and re-provision a fresh account from the family plan before resuming that participant's slice.

## Purpose limitation

Everything above operates under the pilot's data-handling invariant (decision `d0979cce-07d1-43dd-9f15-e1562f38ed18`, §Invariants → *Personal data is held only for processing*):

> Personal data (listening events, replay queues, RootProfile snapshots) is held by whoever processes it — the user's own machine or a processing node — solely to produce that user's RootProfile: never for the operator's own use, never retained past delivery of the profile, never in a shared store.

The derive → deliver → purge procedure above is how that invariant is actually enforced on the node: nothing personal survives past step 3, and the only thing that persists across participants is the anonymous track-level pool.
