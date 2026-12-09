# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Transactional storage of immutable recording manifests; no image IO."""

from posetrak.sync.recording import (
    RecordingChapter,
    canonical,
    make_recording,
    native_ledger,
    require,
)
from .sync_storage import _object


class RecordingRepository:
    def __init__(self, connection):
        self.connection = connection

    def _sources(self, recording):
        for chapter in recording.chapters:
            row = self.connection.execute(
                "SELECT shot_id,camera_instance_id,first_video_frame,last_video_frame,sha256 "
                "FROM capture_videos WHERE id=?",
                (chapter.source_video_id,),
            ).fetchone()
            require(
                row is not None
                and row[0] == recording.capture_id
                and row[1] == recording.camera_instance_id,
                "Chapter capture/camera mismatch",
                "source_mismatch",
            )
            require(
                row[2] == 0 and row[3] == len(chapter.ledger.frames) - 1,
                "Complete chapter bounds required",
                "source_mismatch",
            )
            require(
                row[4] is None or row[4] == chapter.ledger.source_sha256,
                "Chapter source hash mismatch",
                "source_mismatch",
            )

    def put(self, recording):
        expected = make_recording(
            recording.capture_id, recording.camera_instance_id, recording.chapters
        )
        require(expected == recording, "Recording identity mismatch")
        self._sources(recording)
        conn = self.connection
        if conn.execute(
            "SELECT 1 FROM camera_recordings WHERE id=?", (recording.id,)
        ).fetchone():
            require(
                self.load(recording.id) == recording, "Immutable recording conflict"
            )
            return recording
        conn.execute("SAVEPOINT write_recording")
        try:
            for chapter in recording.chapters:
                ledger = chapter.ledger
                old = conn.execute(
                    "SELECT source_sha256,payload_json FROM sync_frame_ledgers WHERE id=?",
                    (ledger.id,),
                ).fetchone()
                if old:
                    require(
                        old[0] == ledger.source_sha256
                        and native_ledger(_object(old[1])) == ledger,
                        "Immutable ledger conflict",
                    )
                else:
                    conn.execute(
                        "INSERT INTO sync_frame_ledgers VALUES (?,?,?)",
                        (ledger.id, ledger.source_sha256, canonical(ledger.to_dict())),
                    )
            conn.execute(
                "INSERT INTO camera_recordings VALUES (?,?,?,?,?,?)",
                (
                    recording.id,
                    recording.capture_id,
                    recording.camera_instance_id,
                    "posetrak.camera-recording.v1",
                    recording.index_space_id,
                    recording.frame_count,
                ),
            )
            first = 0
            for position, chapter in enumerate(recording.chapters):
                end = first + len(chapter.ledger.frames)
                conn.execute(
                    "INSERT INTO recording_chapters VALUES (?,?,?,?,?,?,?,?)",
                    (
                        recording.id,
                        position,
                        chapter.source_video_id,
                        chapter.ledger.id,
                        chapter.width,
                        chapter.height,
                        first,
                        end,
                    ),
                )
                first = end
            require(
                self.load(recording.id) == recording, "Recording round-trip mismatch"
            )
            conn.execute("RELEASE write_recording")
        except BaseException:
            conn.execute("ROLLBACK TO write_recording")
            conn.execute("RELEASE write_recording")
            raise
        return recording

    def load(self, recording_id):
        conn = self.connection
        owner = conn.execute(
            "SELECT capture_id,camera_instance_id,identity_version,index_space_id,frame_count "
            "FROM camera_recordings WHERE id=?",
            (recording_id,),
        ).fetchone()
        require(owner is not None, "Unknown recording", "unknown_recording")
        require(
            owner[2] == "posetrak.camera-recording.v1", "Unsupported recording version"
        )
        rows = conn.execute(
            "SELECT c.position,c.source_video_id,c.ledger_id,c.width,c.height,c.global_first,c.global_end,"
            "l.source_sha256,l.payload_json FROM recording_chapters c "
            "LEFT JOIN sync_frame_ledgers l ON l.id=c.ledger_id "
            "WHERE c.recording_id=? ORDER BY c.position",
            (recording_id,),
        ).fetchall()
        chapters, first = [], 0
        for position, row in enumerate(rows):
            require(
                row[0] == position and row[5] == first and row[8] is not None,
                "Incomplete recording segment map",
            )
            ledger = native_ledger(_object(row[8]))
            require(
                ledger.id == row[2]
                and ledger.source_sha256 == row[7]
                and row[6] - row[5] == len(ledger.frames),
                "Chapter ledger/map mismatch",
            )
            chapters.append(RecordingChapter(row[1], ledger, row[3], row[4]))
            first = row[6]
        result = make_recording(owner[0], owner[1], chapters)
        require(
            result.id == recording_id
            and result.index_space_id == owner[3]
            and result.frame_count == owner[4],
            "Recording digest/count mismatch",
        )
        self._sources(result)
        return result
