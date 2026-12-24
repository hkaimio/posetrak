# Recording a session with the capture daemon

The capture daemon `posetrak-capture` controls the cameras from a phone. Give it one directory for each session:

```bash
posetrak-capture serve D:/captures/dojo
```

The computer needs [exiftool](https://exiftool.org) on its PATH: it tells in which mode a video was recorded, and without
it no capture is timed. The daemon warns when it is missing.

The first line it prints says which session is used:

```text
new session D:\captures\dojo\session.db with 0 captures; videos go to D:\captures\dojo\videos
```

| In the directory | What it is |
|---|---|
| `session.db` | The session. Open it in Posetrak to look at the captures, also while the daemon runs |
| `videos/capture-001/` | The videos of capture 1, and what else belongs to it |
| `session.db.wand-ingestion/`, `session.wand-targets/` | The timing analysis, and the beacon or wand it uses |

The cameras, the access token and the other settings still come from the configuration file
(`posetrak-capture init-config` makes one).

**To continue a session**, on the same day or later, start the daemon with the same directory. The new captures get the
next numbers. The session database may have another name than `session.db`, as long as it is the only session in the
directory. With several, the daemon names them and does not start.

**To begin a new session**, give a directory that does not exist yet.

**To copy a session** to another disk or computer:

1. Stop the daemon with Ctrl+C, and close Posetrak.
2. Copy the whole directory.
3. Open `session.db` of the copy in Posetrak, or start the daemon with the copy to record more captures there.

**Without a directory** the daemon uses `session_db` and `offload_dir` of the configuration. With one, those two and
`wand_output_dir` are not used.
