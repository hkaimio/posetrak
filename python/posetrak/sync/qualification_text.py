# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Why a wand timing is or is not selectable, in words with what to do."""

_CAPTURE = {
    "at_least_two_requested_cameras_required":
        "Only one camera was analysed. Analyse at least two together.",
    "fewer_than_two_timed_cameras":
        "Fewer than two cameras have a timing. Record a take where at least two cameras see "
        "the lit wand steadily.",
    "not_compared":
        "The two cameras are not compared with each other: too little footage shows the beacon "
        "to both at once.",
    # The two "three" codes are in records stored when a timing needed three cameras.
    "at_least_three_requested_cameras_required":
        "Fewer than three cameras were analysed. Analyse at least three together.",
    "no_common_observed_span":
        "There is no stretch of the take where all cameras with a fine clock read the wand at "
        "once. Leave out the camera that sees it least, or record a take where all cameras see it.",
    "incompatible_emission_epoch_or_reference":
        "The cameras do not follow the same run of the wand. Analyse files of one take.",
    "fewer_than_three_timed_cameras":
        "Fewer than three cameras have a timing. Record a take where at least three cameras see "
        "the lit wand steadily.",
}
_DISCONNECTED = (
    "The cameras do not share enough check footage to compare their clocks. Create the wand "
    "sync again with twice as many check windows.")
_CAMERA = {
    "not_fine_decoded": "the wand's code could not be read exactly. Check that this camera "
                        "sees the lit wand, or leave it out.",
    "no_observed_support": "no frame reads the wand. Leave this camera out.",
    "ambiguous_time_domain": "the file's own time stamps overlap. Leave this camera out.",
    "insufficient_calibration": "too little footage shows the wand to find the clock. Leave "
                                "this camera out.",
    "unresolved_clock_or_coarse_only": "the clock was only found roughly. Check that this "
                                       "camera sees the wand well, or leave it out.",
    "unresolved_epoch_contradiction": "parts of the footage give different clocks. Analyse "
                                      "again with more check windows, or leave this camera out.",
    "local_rejection": "some frames disagree with its clock and stay untimed. The timing can "
                       "still be used.",
    "coarse_timing": "timed from the wand's code only, to about ±5–10 ms. Enough for most "
                     "movement; fast movement needs a fine clock.",
    "beacon_not_seen_long_enough": "beacon not seen long enough for a quick timing.",
    "beacon_not_still": "the beacon did not stay in one place.",
    "only_quick": "only a few seconds of its video were read. To read the whole video: posetrak --session DB "
                  "sync analyze --capture CAPTURE --whole --camera CAMERA, or in the main app the Timing step's "
                  "“Find again from wand…”.",
    "none_timing": "has no timing and is left out. Make sure this camera sees the lit wand "
                   "steadily, face-on, for a few seconds.",
    "coarse_held_out_contradiction": "a check window reads a different wand time than its "
                                     "coarse clock. Leave this camera out.",
    "no_coarse_held_out_lock": "no check window reads the wand's code, so its coarse clock is "
                               "unchecked. Analyse again with more check windows, or leave this "
                               "camera out.",
}


# The stored status codes of a qualification in the words shown wherever the state is displayed.
STATE_WORDS = {
    "ready": "Ready",
    "partial": "Ready, see notes",
    "needs-attention": "Needs a look",
}


def state_word(status) -> str:
    """The displayed word for a stored qualification status; an unknown code is shown as it is."""
    return STATE_WORDS.get(status, status)


def timing_words(status, levels, quick, cameras) -> str:
    """The state of a capture's timing, how it was made and how complete it is: "Ready · quick · 3 of 5 cameras".

    Args:
        status: The stored qualification status.
        levels: Camera id to timing level of the cameras in the timing, or None if not recorded.
        quick: Whether a camera was timed from a few stretches of its video only.
        cameras: How many cameras the capture has.

    Returns:
        The words, the same wherever a timing is shown.
    """
    count = "" if levels is None else f"{sum(v != 'none' for v in levels.values())} of {cameras} cameras"
    return " · ".join(filter(None, [state_word(status), "quick" if quick else "", count]))


# A camera's timing level (posetrak.sync.wand_qualification.LEVELS) in words.
LEVEL_WORDS = {
    "fine": "fine (within 1 ms)",
    "coarse": "coarse (wand code only, about ±5–10 ms)",
    "none": "none (left out)",
}


def level_lines(levels, camera_names) -> list[str]:
    """One line naming each camera's timing level.

    Args:
        levels: Camera id to level, as a qualification's ``camera_levels``.
        camera_names: Camera id to display label.

    Returns:
        A one-line list, or an empty list when the record names no levels.
    """
    if not levels:
        return []
    return ["Timing per camera: " + "; ".join(
        f"{camera_names.get(c, c)} {LEVEL_WORDS[level]}"
        for c, level in sorted(levels.items(), key=lambda item: camera_names.get(item[0], item[0])))]


def explain(reasons, camera_names) -> list[str]:
    """One sentence per reason code; *camera_names* maps camera ids to labels."""
    lines = []
    for code in reasons:
        parts = code.split(":")
        if code.startswith("held_out"):
            text = _DISCONNECTED
        elif code in _CAPTURE:
            text = _CAPTURE[code]
        elif len(parts) > 1:
            camera = camera_names.get(parts[0], parts[0])
            rest = parts[2:] if parts[1].startswith("domain") else parts[1:]
            what = _CAMERA.get(rest[0])
            what = what and what.replace("--camera CAMERA", f'--camera "{camera}"')
            text = f"{camera}: {what}" if what else f"{camera}: {':'.join(rest)}"
        else:
            text = code
        if text not in lines:
            lines.append(text)
    return lines
