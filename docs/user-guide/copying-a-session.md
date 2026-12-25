# Copying a session to another place

## Bringing a capture's videos into the session

Opening a capture folder leaves its videos where they are, and the session stores their paths. To have them in
the session's directory instead, tick **Copy the videos into this session's directory** in the **Open capture
folder** window, which shows their size and the free space, or use

    posetrak -s session.db capture import FOLDER --copy

- The capture folder is copied to `videos/capture-NNN/` beside `session.db`, with the number the capture has in
  this session. Every file is verified, and the original is not changed.
- An interrupted copy leaves nothing half copied in the session. Do the same again and it goes on.
- Doing it again later brings only what is new. For a capture that was opened without copying, it copies the
  videos and changes their paths.
- A folder that holds another capture is never overwritten. A file of the copy that is newer than the source's,
  such as a `capture.db` exported from this session, is kept and named; to take in what changed in the source,
  open it without copying.
- `FOLDER` may be a folder of capture folders, and several can be given.

## Moving the session

Keep a session in one directory: `session.db`, and the videos and capture folders in subfolders of it. Such a
directory can be moved, renamed, or copied to another disk or computer.

1. Stop the capture daemon if it uses the session, and close Posetrak. The last changes may otherwise be missing in
   the copy.
2. Copy the **whole directory**, not only `session.db`. Leave the folders inside as they are.
3. Open `session.db` in the new place, with the application or a command.

Posetrak notices that videos are missing at their old place, looks for them beside `session.db`, and says what it
found: "This session was moved: 12 videos found here, 2 not found." Timings, detections and tracking results stay
valid; nothing is calculated again.

- **You may open the session before all videos have arrived.** Each time it is opened, the missing ones are looked
  for again.
- **While the original can still be reached, a copy may use the original's videos.** They are the same files. When
  the original is gone, the copy finds its own.
- **A video is never taken by its name alone**, because cameras use the same names every day. When Posetrak cannot
  tell quickly whether a file is the right one, it says so. This command then reads the whole files, which can take
  some minutes: `posetrak -s session.db video relocate --by-hash`
- **Videos outside the directory** do not come along. Copy them too, and give their new place with
  `posetrak -s session.db video relocate --from OLD --to NEW`.
- To take only **one capture** into another session, use **Export capture** under **Details** on its page, copy its folder, and open that
  folder in the other session.
- Do not have the same session open on two computers at once.
