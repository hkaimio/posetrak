# Copying a session to another place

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
- **Capture folders in the copy are not kept up to date by themselves.** Use **Write now** on the capture, or
  `posetrak capture write-folder`, once if you want that.
- Do not have the same session open on two computers at once.
