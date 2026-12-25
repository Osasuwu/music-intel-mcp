## Shared embedding base (#265)

> **Status: locked by the owner on 2026-12-25, not deployed.** Friends run only the collector and their embeddings arrive in a common base. He decided four things: a new free Supabase project of his own; the installer handed over by him, unsigned, to the first friends; a link between a row and its sender for 30 days, with titles visible to him and the friends told so; the app downloads the model from its publisher. Creating the project, building the binary and handing it over are his own steps.

A **shared base** is one Postgres project that holds track-level embeddings from several people: the owner's own captures and what his friends' collectors send. Code: `supabase/shared_base/schema.sql` (the base), `shared_base.py` (the client), `shared_base_owner.py` (the owner's commands). It is not the node pool (`data/pool/`): the pool is what `analyze` and the replay queue read, and the base does not feed it.

**Why now.** #265 made a transfer wait for a measured overlap, because its gain was replay hours saved. The goal here is another one: embeddings of music the owner does not listen to. Overlap says nothing about that, so the bar does not apply.

**What reads it.** Nothing yet. Three things keep the collection usable for a reader that does not exist:

- every record names its window, so records of different windows are never mixed (#313);
- the friend's app ([Friends' collector](friends-collector.md)) keeps an embedding of every ~20 s of the track on their PC, so that another window (#312) can be computed there without listening again;
- before the first friend starts, the owner's own live captures are compared with his replay captures of the same tracks.

### One record

| Field | Note |
|---|---|
| `track_key` | A friend's record: always `name:<title>\x1f<artist>`, normalised (`normalize_track_name`). It is not resolved: the friend's app has no keys and no ids. The owner's records keep their own key |
| `title`, `artist` | As Spotify shows them. Needed to find the id later |
| `embedding` | 1280 × float16, 2,560 bytes |
| `fingerprint` | Raw chromaprint. It confirms later that two keys are one recording |
| `model_version`, `capture_source`, `window_start_s`, `window_len_s`, `gain_mode` | As in the pool record |
| `app_version` | Finds the rows of a faulty build |

Not in it: the time, the person, the app, the loudness (`input_rms` follows a person's volume setting) and the tags (the classifier computes them from the embedding). `WireRecord` forbids any other field, and the base refuses one.

### Rules of the base

- **Closed tables.** The key inside the app is public by design. The tables are in a schema the REST API does not serve, and the only entrances are functions that take a personal code.
- **Codes.** 130 random bits. The base keeps the SHA-256. A friend's code can add records of its own captures (`name:` keys, source `live`), up to 600 a day, and delete its own. It cannot read anything, or add under a Spotify, ISRC or MusicBrainz id. The owner's code can read, invite and revoke.
- **Repeats.** A row is known by the hash of its embedding and key, so a record sent twice is one row. A plain unique key over the window columns would not do it: an unknown window start is null, and nulls are never equal.
- **Several captures of one track.** Up to three are kept per key, model, source and window. They check each other, and a bad first capture does not block a good second one.
- **What the sender learns.** `taken` for a new record, for a repeat and for a fourth capture alike. Otherwise a friend could find out what the others listen to.
- **Later or never.** A spent quota, a full base and a model version the base does not know yet mean `later`, and the client keeps the record. Only a malformed record is `refused`, and a newer version of the app offers it again.
- **Who sent a row**, and on what day, is kept for 30 days in a separate table. That is what `shared_forget` and `shared-revoke --delete-rows` work with. After that nobody can tell, and nobody can take the row back. There are only a few contributors, so "anonymous" would be too strong a word: a track the owner never plays came from one of three people.
- **Size.** A row takes about 9.5 KB. The base stops at 45,000 rows, below the free plan's 500 MB. The owner's replay queue is about 12,500 tracks.

### The free plan sleeps and has no backups

Supabase pauses a free project after a week with too little database activity, and can restore a paused one for 90 days (its FAQ and changelog, read 2026-12-25). The free plan has no backups. So:

- **Nothing is lost while it sleeps.** A paused project answers with an error, not with a verdict, and a record is finished only by a verdict. The friend's app keeps its files and tries again within the hour. The recording goes on.
- **It is kept awake by use.** Every running friend's app asks the base several times a day, and the owner's PC runs `shared-pull` once a day. Supabase calls a few requests a day usually enough, not guaranteed. It mails the owner before a pause, and he restores the project with one button.
- **The daily pull is the backup.** `shared-restore` fills a new project from the copy and lets in the codes the friends already have, except ended ones. The daily quota splits a full base over three runs. The friends then need a build with the new address, and keep their codes. The links are not in the copy, so after a restore a friend can no longer take back the older rows by themselves.

### The owner's side

| Command | What it does |
|---|---|
| `shared-owner-code` | Makes the owner's code, once. The code stays in `<data root>/shared_base/owner-code.txt`; what is printed is the SQL line with its hash |
| `shared-invite --name … [--installer …]` | Makes a code and a copy of the installer named with it. The name stays in `<data root>/shared_base/invites.jsonl` |
| `shared-push --source …` | Sends his own records. Each source is named explicitly: replay records can wait for the window decision (#312) |
| `shared-pull` | Updates the local copy, `shared_base.sqlite` beside the pool. Runs daily: it is the only backup. Deletions reach it too |
| `shared-restore` | Fills a new, empty project from the copy. The old copy stays under another name |
| `shared-status`, `shared-revoke` | Size, contributors, ending a code |

The copy is not a pool on purpose. A friend's record in the pool would take a slot under first-write-wins, and in the timbre step it would sit in another window group.

### Rejected

- **A code-free app that anyone may use.** No way to stop one sender or to undo what they sent.
- **A bot token or an API key inside the app.** Whoever unpacks the app holds everything that key can do.
- **The owner's PC as the server.** It has to be on, and it opens his PC to the internet.
- **Files sent by hand.** That is the setup work the friends should not have.
- **Vectors in `pgvector`.** Nothing searches the base yet, and float16 bytes take half the room. Converting later is one statement.
