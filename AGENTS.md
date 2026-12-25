# AGENTS.md — music-intel-mcp

Three-way split (mirrors Jarvis convention):
- **`AGENTS.md`** (this file) — *rules*: process, conventions, what to do, what NOT to do. It is the sole project-rules file; Claude Code reads it natively, so there is deliberately no `CLAUDE.md` (any `CLAUDE.md`, `.claude/CLAUDE.md` or `CLAUDE.local.md` would shadow it).
- **`GLOSSARY.md`** — *domain model index*: the Glossary, the Invariants pointer, and a **section index** with one line per domain section — its file under `docs/domain/` and a "read when" clause. Read the Glossary and the index, then open only the `docs/domain/` file the task needs; there is no reason to read the whole domain model. Grows through `/grill`: a new term goes into the Glossary, a new section gets its own `docs/domain/` file plus an index line. Authoritative source for product terminology. Its `## Invariants` section is extracted into `INVARIANTS.md` (imported below) so the domain invariants arrive in every session without an agent having to go fetch `GLOSSARY.md`.
- Identity — an agent working here is a senior peer on a single-principal project: concise, direct, opinionated, honest about what it does not know, and it leads with the answer or the action. This file and `GLOSSARY.md` carry everything a session needs; nothing is inherited from outside the repo.

@INVARIANTS.md

## What this project is

Anti-bubble track-level music recommender. Reverses Spotify's "what you'll definitely like" bias — surfaces tracks likely to surprise/disappoint with high upside.

**Three pillars:** Understand (analytics) → Discover (recommend) → Act (playlist push + MCP for Jarvis).

Product details, data sources, pipelines, architectural decisions and open questions → the section index in `GLOSSARY.md`, which points at the `docs/domain/` file for each.

## Stop-points (gates)

1. **`/grill` before code that decides product behavior.** The domain model is filled in — the V0 engine and the pilot slices were each grilled and their resolved state is in `GLOSSARY.md` / `docs/domain/` — so the gate is per change, not a one-time project gate. Setup-level work (workflows, AGENTS.md, labels, deps) is fine. Anything that decides product behavior (recommendation strategy, similarity scoring, data schema, MCP tool surface, a new pipeline or ingestion source) runs the grill trigger checkbox: does it touch user-visible behavior, domain logic or algorithmics, need tests whose "correct" is not obvious, or cross existing non-trivial code? ≥1 yes ⇒ `/grill` first. Setup itself is 0 yes ⇒ proceed.

2. **No mechanical port from the `legacy/java` branch** (also tagged `v0-uni`; not a directory on `main` — read it with `git show origin/legacy/java:<path>`). Java code is uni-grade reference for *what existed*, not a TZ for what to build. Read it for credentials/data layout only.

## Definition of Done

Before marking any task complete:

1. **Tests are green** — pytest + ruff + pre-commit all pass. CI status is the source of truth, not local "looks fine".
2. **No hardcoded secrets** — `.env.example` declares the metadata; values live in `.env` (gitignored) or the host env.
3. **The domain model reflects the change** — a new term goes into the Glossary in `GLOSSARY.md`; a new invariant into `INVARIANTS.md`; a change to a documented area into its `docs/domain/` file; a new area into a new `docs/domain/` file plus a section-index line in `GLOSSARY.md`. Don't let the domain docs drift behind code.
4. **Decisions are recorded in the repo** — a non-obvious decision or learning goes into the PR body (a "Decisions & Alternatives" section: what was chosen, why, what was rejected) and, once resolved, into `GLOSSARY.md` / `docs/domain/`. Code captures *what*; the PR and the domain docs capture *why*.

## Process

- **Branches** from `main`. One issue → one PR. PR body must `Closes #NNN` (an issue in another repo: `Closes owner/repo#NNN` or its URL; `Refs #NNN` links a partial-work PR without closing), or carry the `priority:critical` label (hotfix), or contain a `[no-issue]` line of its own in the body, or as the title's last token (drive-by / artifact PRs, e.g. grill GLOSSARY.md notes), or use a `refactor:` / `refactor(scope):` title prefix — the four lanes of the universal owned-repo contract (jarvis#428).
- **Decisions** are recorded in the PR body and, once resolved, in `GLOSSARY.md` and `docs/domain/`, which capture *resolved* state; ephemeral debate goes to GitHub Discussions.
- **TDD where the domain decides correctness** — recommendation scoring, similarity, anti-bubble penalty, importers. Write the failing test that defines "right answer" before the implementation.
- **Vertical slices, not horizontal.** Each issue ships end-to-end (data → logic → test → CLI/output). Don't do "all loaders, then all scoring, then all output".
- **No `git add -A`** in scratch-heavy directories. Use explicit paths.

## Merge rules

Merging into `main` is gated by five required CI checks, enforced by branch protection (no cooperation needed from the author): `lint`, `test`, `require-linked-issue`, `verify-verdict` (the code-review verdict; its rule is `docs/ci-gates.md`) and `waiting-human-review`. The branch must be up to date with `main` before it merges.

- **`waiting-human-review` is the merge hold.** Once the owner's review is requested, it is red until he approves the PR's current head on GitHub; a comment or an approval of an older commit does not count. A pending request to anyone else holds it too, and so does the `waiting-human-review` label, a hold put on by hand. Being required, it blocks auto-merge. Agents never remove the label or the request, and never approve. A PR with no such status (a fork's, or a run that never started) gets one from `gh workflow run waiting-human-review.yml -f pr_number=<N>`.
- **A PR that waits for the owner is opened by `osasuwu-bot`.** GitHub lets nobody approve their own PR, and attended and cloud sessions work under his login. So push the branch, bring it up to date with `main`, then run `python -X utf8 ~/.claude/plugins/marketplaces/jarvis-private/scripts/bot_pr.py --review --title "…" --body-file <file>` in place of `gh pr create`. An unattended session is the bot already: `gh pr create --reviewer Osasuwu`. A push after his approval needs a new one.
- **Drafts are the manual hold.** GitHub will not merge a draft; keep a PR in draft while a person's attention is owed. Mark it ready only when the work is done.
- **Auto-merge** is enabled on the repo: once the required checks are green, `gh pr merge <PR> --auto --squash` queues the merge. Holding HIGH and CRITICAL PRs (the `Risk:` line in the PR body) is advisory, not enforced by a check: the author requests the owner's review at creation, as above, and queues auto-merge, so the PR merges by itself once he approves.
- **Admin-merge is not a shortcut.** `main` does not enforce its rules on admins, so a bypass is technically possible; it is sanctioned in exactly two cases: a PR the review bot structurally cannot review (it edits the review workflow itself, `gate-machinery`), or a *false-failing* gate (a bug in the gate, not the PR), the latter once per gate with a tracking issue for the root cause linked in the merge comment. A second bypass of the same gate means fix the gate. The owner runs an admin-merge, never an agent; an agent that hits one of these cases stops and names it.
- **Never push to `main`**; every change is a branch and a PR. No force-push, no `--no-verify`.
- A gate that cannot run is not a gate that passed: a missing review is not an approval.

## Test rules

Before adding, changing, deleting or reviewing a test, read [`docs/test-quality.md`](docs/test-quality.md). One question decides every case: would this test go red if the behaviour it is named after broke? A pass count is not evidence of that. Each added or changed test gets a mutation probe against the production file, recorded in the PR's `## Testing`.

## Project-specific rules

- **External APIs are rate-limited and rate-cost real money** — cache aggressively. Shared track-level metadata → Supabase Postgres (anonymous, 90-day TTL per entry, see `docs/domain/shared-store-schema.md`). Per-user data → local JSON/JSONL files under the data root (see *Per-user data on disk* below); never to the cloud at V0/V1. Tests must not call live APIs; use fixtures or `respx`-style mocks.
- **AcousticBrainz / MusicBrainz dumps live OUTSIDE the repo** — in `.scratch/` (gitignored, local-only) or at the paths named by `MUSICBRAINZ_DUMP_DIR`, `ACOUSTICBRAINZ_DUMP_DIR` and `MUSICBRAINZ_ISRC_INDEX` (declared in `.env.example`). Never commit the dump.
- **Spotify API scope is constrained** — our app is NOT grandfathered: no audio-features, no related-artists, no recommendations endpoints. ISRC waterfall via MusicBrainz dump is the fallback. Document any new endpoint dependency in the relevant `docs/domain/` file.

## Per-user data on disk

Personal data (listening history, RootProfile snapshots, analyses, tokens) lives in a local **data root**, never in the repo and never in the cloud. Resolution order, from `resolve_data_root()` in `src/music_intel_mcp/store.py`:

1. the `--data-dir` flag of the `music-intel` subcommand;
2. else the `MUSIC_INTEL_DATA_DIR` environment variable — the CLI first loads the nearest gitignored `.env` (searched upward from the invocation directory) into the environment (host env wins), so the variable may be set there;
3. else `./data`, relative to the directory the CLI is run from.

`/data/` is gitignored, so the data root never exists on `main` and a fresh git worktree has none — the real one is wherever the user runs the CLI (usually their main checkout). Layout under the root: `history.jsonl` (listening events), `profiles/<snapshot>.json` (RootProfile snapshots), `library.json`, `audio_analysis/`, `fingerprints/`, `aliases.jsonl`, `identity/` and `artist_identity/` caches, capture/replay journals (`*.jsonl`). `spotify_user_token.json` and `spotify_replay_token.json` are OAuth credentials — never read or print them. Pilot participants get their own transient root, `data/participants/<id>/` on the processing node (`docs/pilot-runbook.md`), deleted by `music-intel purge`.

**Finding the root without reading env files.** Never open, `cat` or grep `.env` to look for the path. Instead: (a) check for `data/` in the checkout the user runs the CLI from; (b) check `MUSIC_INTEL_DATA_DIR` in the host environment; (c) if still unknown, from that checkout print the root through the CLI's own resolver — this prints only the path, never a credential:

```
PYTHONPATH=src python -c "from dotenv import load_dotenv, find_dotenv; load_dotenv(find_dotenv(usecwd=True)); from music_intel_mcp.store import resolve_data_root; print(resolve_data_root(None).resolve())"
```

If none of these settles it, ask the user for the path.

## Experiments

Every experiment, on personal or synthetic data, runs through `exp run` of the owner's experiment layer (the `experiment` skill of his jarvis-private plugin), with this repo's settings in `experiments/exp.toml`. Its record, index, key registry, approvals and raw channels stay in the checkout's git-ignored `data/experiments/`, wherever the data root itself is.

- **Run it from the main checkout.** A worktree has its own `data/`, which goes with the worktree when it is removed.
- **A harness writes each result when it has it**, as a flushed row through `scripts/exp_rows.py`: `open_rows` for a loop, `map_rows` for a process pool. A result held until the end is lost when the run is killed.
- **`--input` names the files the harness reads, never the data root folder**: the root holds a token file.
- **Nothing from the record of a run on personal data goes into an issue or a PR beyond aggregates.** This repo is public.
- Experiments on public metadata, whose summary belongs in git, wait for #348.

## Key files

| What | Where |
|---|---|
| Domain model index (Glossary + section index) | `GLOSSARY.md` |
| Domain model sections | `docs/domain/` |
| Domain invariants (imported every session) | `INVARIANTS.md` |
| Per-user data root resolver | `src/music_intel_mcp/store.py` (`resolve_data_root`) |
| Pilot operator runbook | `docs/pilot-runbook.md` |
| Python package | `src/music_intel_mcp/` |
| Tests | `tests/` |
| Workflows | `.github/workflows/` |
| Pre-commit | `.pre-commit-config.yaml` |
| Java archive | branch `legacy/java`, tag `v0-uni` — git refs, not paths on `main` (read-only reference) |
