## Friends' collector (#367)

> **Status: locked by the owner on 2026-12-25** (his four decisions are in [Shared embedding base](shared-embedding-base.md)). No friend has the app: first it runs for a day on the owner's PC with a real Spotify.

The app a friend installs: one window with the terms and one button, then a tray icon. It records whole tracks from the Spotify desktop app and sends their embeddings to the shared base. It is a different program from the owner's tray collector (`desktop_app.py`), which knows his history and his keys and stores under his data root. Code: `track_capture.py` (what is recorded), `friend_app.py` (the two loops, the icon), `friend_window.py` (the terms), `packaging/` (the installer).

**The recording follows the track.** The owner's loop takes a window from wherever he is in a track. For a base that other people fill, a record is the track's beginning (both follow the title with `track_sound.py`, #368):

- it starts only when one playing track gives way to another within 5 s. A resumed track, or one that already plays when the app starts, began at an unknown place and is left alone;
- it ends when the title changes or the playback stops, and its last 3 s are dropped, since the title change is seen up to a poll late;
- under 120 s nothing is kept, and over 15 minutes neither: that is a podcast or a mix. A shorter podcast episode does get in, and the terms say so;
- `window_start_s` is therefore 0, true to a second or two. The owner's live records have an unknown start, so the two are different window groups.

**Blocks for a later window.** `track_blocks/<record>.npz` holds one embedding per 20.48 s of the track (ten mel patches, each block scaled to its own RMS), about 30 KB a track. When #312 settles on another window, the friend's PC can build it from the blocks. A silent block is a row of NaN.

**No classifier, no lookups.** Tags are computed from the embedding, so the app downloads one model file and not two pairs. Identity stays the title and artist; finding the real id is the owner's side, which has the keys.

**The terms are code.** `FIELD_LINES` names every field of `WireRecord`, and a test fails when a field has no line. A change of meaning raises `CONSENT_VERSION`, and the app asks again. Without the consent file `FriendCollector` cannot be constructed.

**Leaving.** "Delete what I sent" and the uninstaller call `shared_forget`: it deletes the rows still linked to the code (30 days) and ends the code. The app then takes itself out of the start at login.

**What a friend's log holds.** Outcomes and errors, no track names, so it can be sent to the owner as it is.

**Known gaps.**

- A seek inside the first 120 s is not seen.
- Spotify's own volume below about −40 dBFS makes tracks "too quiet" (the same gate as everywhere).
- A new version is announced, not installed: the owner sends a new file.
- Nothing here has met a real Spotify yet: CI has none.
