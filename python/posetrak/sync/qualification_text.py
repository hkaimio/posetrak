# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Why a wand timing is or is not selectable, in words with what to do."""

_CAPTURE = {
    "at_least_two_requested_cameras_required":
        "Only one camera was analysed. Analyse at least two together.",
    "fewer_than_two_timed_cameras":
        "Fewer than two cameras have a timing. Record a capture where at least two cameras see "
        "the lit wand steadily.",
    "not_compared":
        "The two cameras are not compared with each other: too little footage shows the beacon "
        "to both at once.",
    "leds_not_at_survey":
        "The beacon's LEDs are not where its survey puts them: the strip or a marker has moved. "
        "Survey the beacon again.",
    # The two "three" codes are in records stored when a timing needed three cameras.
    "at_least_three_requested_cameras_required":
        "Fewer than three cameras were analysed. Analyse at least three together.",
    "no_common_observed_span":
        "There is no stretch of the capture where all cameras with a fine clock read the wand at "
        "once. Leave out the camera that sees it least, or record a capture where all cameras see it.",
    "incompatible_emission_epoch_or_reference":
        "The cameras do not follow the same run of the wand. Analyse files of one capture.",
    "fewer_than_three_timed_cameras":
        "Fewer than three cameras have a timing. Record a capture where at least three cameras see "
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
    "code_not_read": "the beacon is seen, but its code could not be read.",
    "beacon_not_still": "the beacon did not stay in one place.",
    "only_quick": "only a few seconds of its video were read. To read the whole video: posetrak --session DB "
                  "sync analyze --capture CAPTURE --whole --camera CAMERA, or in the main app “Time again…” on "
                  "the capture's page, with “Read whole videos” ticked under Details.",
    "none_timing": "has no timing and is left out. Make sure this camera sees the lit wand "
                   "steadily, face-on, for a few seconds.",
    "coarse_held_out_contradiction": "a check window reads a different wand time than the "
                                     "clock from the wand's code. Leave this camera out.",
    "no_coarse_held_out_lock": "no check window reads the wand's code, so its clock is "
                               "unchecked. Analyse again with more check windows, or leave this "
                               "camera out.",
}


# The stored status codes of a qualification in the words shown wherever the state is displayed.
STATE_WORDS = {
    "ready": "Ready",
    "partial": "Ready, see notes",
    "needs-attention": "Needs a look",
}


# How the time of a frame is known, by its stored support kind (posetrak.sync.values.SupportKind). "quick" is not
# stored: it is an "unqualified" frame of a camera of which only a few stretches were read, where that is normal.
SUPPORT_WORDS = {
    "observed": "wand seen",
    "predicted": "estimated",
    "coarse": "wand code only",
    "unqualified": "estimated, long gap",
    "quick": "quick",
}
#: The reason a time map gives for the frames of a camera with a manual sync, and the word for it everywhere.
MANUAL_REASON, MANUAL_WORD = "manual_sync", "manual sync"
LEFT_OUT_WORD = "left out"


def support_word(kind, reason=None) -> str:
    """The displayed words for a support kind; an unknown one is shown as it is. *reason* is that of the frame's
    time, which tells a manual sync."""
    if str(reason) == MANUAL_REASON:
        return MANUAL_WORD
    return SUPPORT_WORDS.get(str(kind), str(kind))


def state_word(status) -> str:
    """The displayed word for a stored qualification status; an unknown code is shown as it is."""
    return STATE_WORDS.get(status, status)


def aside_words(manual, left_out) -> str:
    """What follows the count of timed cameras: ", 1 manual sync, gopro13_02 left out"; arguments as in
    :func:`timing_words`."""
    return (f", {manual} {MANUAL_WORD}{'s' if manual > 1 else ''}" if manual else "") + "".join(
        f", {label} {LEFT_OUT_WORD}" for label in left_out)


def timing_words(status, levels, quick, cameras, manual=0, left_out=()) -> str:
    """The state of a capture's timing, how it was made and how complete it is: "Ready · quick · 3 of 5 cameras".

    A camera with a manual sync is not among the "3", and is named by itself: "…, 1 manual sync".

    Args:
        status: The stored qualification status.
        levels: Camera id to timing level of the cameras in the timing, or None if not recorded.
        quick: Whether a camera was timed from a few stretches of its video only.
        cameras: How many cameras the capture has.
        manual: How many cameras have a manual sync.
        left_out: Labels of the cameras a person left out.

    Returns:
        The words, the same wherever a timing is shown.
    """
    count = "" if levels is None else f"{sum(v != 'none' for v in levels.values())} of {cameras} cameras"
    count += aside_words(manual, left_out)
    return " · ".join(filter(None, [state_word(status), "quick" if quick else "", count]))


# A camera's timing level (posetrak.sync.wand_qualification.LEVELS) in words.
LEVEL_WORDS = {
    "fine": "fine (within 1 ms)",
    "coarse": "wand code only (about ±5–10 ms)",
    "none": "none (left out)",
    "manual": MANUAL_WORD,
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


_WHOLE = "read the whole video on the computer (posetrak sync analyze --whole)"
_NEXT = "keep the beacon in view of all cameras in the next capture"
#: What a person can do about a timing, by reason code; the first code that applies counts. None: nothing.
#: ``{cameras}`` are the cameras it applies to, ``{whole}`` is to read whole what was only read quickly.
_ADVICE = {
    "no_target": "Choose the beacon or wand in the Settings of the capture page on the phone, then press Retry. If "
                 "none is listed there, survey the beacon on the computer first.",
    "no_decoder": "Install the timing decoder (sync-device) on the computer, then press Retry.",
    "no_lens": "Choose a lens calibration for {cameras} on the computer (posetrak calib default), then press Retry.",
    "no_readout": "Store the readout of the camera mode of {cameras} on the computer (posetrak sync readout set), "
                  "then press Retry.",
    "other_mode": "Set {cameras} to the planned camera mode before the next capture.",
    "leds_not_at_survey": "The beacon's LEDs are not where its survey puts them: survey the beacon again, then time "
                          "this capture on the computer (posetrak sync analyze), which uses the new survey.",
    "code_not_read": "{cameras} saw the beacon but could not read its code: check that the beacon is on, runs the "
                     "timing pattern, is in focus and not too far away, and survey it again if its LED strip may "
                     "have moved.",
    "no_camera_saw_it": "No camera saw the beacon's code: check that the beacon is on and in view of the cameras, "
                        "then record another capture.",
    "incompatible_emission_epoch_or_reference": "Check that all videos are of this capture: the cameras do not follow "
                                                "the same run of the beacon.",
    "beacon_not_still": "Keep the beacon and {cameras} still for the whole capture, and record it again.",
    "failed": "Press Retry to time {cameras} again.",
    "beacon_not_seen_long_enough": "{cameras} saw the beacon too briefly: {whole}, and keep the beacon in "
                                   "view at the start and the end of the next capture.",
    "contradiction": "The clock of {cameras} does not fit all of its video: {whole}.",
    "ambiguous_time_domain": "Leave {cameras} out: the time stamps in its file overlap.",
    "disagreement": "The clocks of the cameras cannot be checked against each other: {whole}.",
    "left_out": "Check that the video of {cameras} is of this capture: it does not agree with the others.",
    "no_video": "Copy the video of {cameras} to the computer to time it too.",
    "coarse_timing": "{cameras} has only a rough timing, about 5 to 10 ms; for a finer one, {whole}.",
    "none_timing": "{cameras} did not read the beacon: {whole}.",
    "insufficient_calibration": "{cameras} saw the beacon too briefly: {whole}.",
    "fewer_than_two_timed_cameras": "Record a capture in which at least two cameras see the beacon.",
    "not_compared": "The two cameras could not be checked against each other: keep the beacon in view of both at the "
                    "same time in the next capture.",
    "retry": "Press Retry. If that does not help, posetrak sync show on the computer says why.",
}
#: Reason codes that share the advice of another one.
_SAME_ADVICE = {
    "unresolved_epoch_contradiction": "contradiction",
    "unresolved_clock_or_coarse_only": "none_timing",
    "coarse_held_out_contradiction": "contradiction",
    "independent_epoch_contradiction": "contradiction",
    "unstable_recalibration": "contradiction",
    "insufficient_clean_fitting_support": "contradiction",
    "missing_independent_coarse_train_or_holdout": "contradiction",
    "missing": "contradiction",
    "at_least_two_requested_cameras_required": "fewer_than_two_timed_cameras",
    "no_coarse_held_out_lock": "contradiction",
    "no_observed_support": "contradiction",
    "no_common_observed_span": "disagreement",
    "held_out_comparison_graph_disconnected": "disagreement",
    "held_out_refit_comparison_graph_disconnected": "disagreement",
}


#: How the provenance of a target begins to say that its survey was accepted over the normal limit.
ACCEPTED_SURVEY = "The beacon's survey was accepted with an LED error over the normal limit of"


def _code(reason):
    """(camera id or None, code) of a reason such as ``CAMERA:domain0:code``."""
    parts = reason.split(":")
    if len(parts) == 1:
        return None, parts[0]
    return parts[0], parts[2] if parts[1].startswith("domain") and len(parts) > 2 else parts[1]


def advice(reasons, camera_names, *, timed=True, quick=()):
    """What a person can do about a timing, in one sentence.

    Args:
        reasons: Reason codes of the qualification, and codes of :data:`_ADVICE`, plain or as ``CAMERA:code``.
        camera_names: Camera id to label.
        timed: Whether any camera has a timing. Without one, cameras that did not see the beacon are not the
            exception, so the beacon is looked at first, and a missing video is only named when nothing else is wrong.
        quick: Ids of the cameras of which only a few stretches were read.

    Returns:
        The sentence of the most important reason, or None when there is nothing to do.
    """
    found = {}
    for camera, code in map(_code, reasons):
        code = _SAME_ADVICE.get(code, code)
        if not timed and code in ("beacon_not_seen_long_enough", "none_timing", "insufficient_calibration"):
            code = "no_camera_saw_it"
        cameras = found.setdefault(code, [])
        if camera and camera not in cameras:
            cameras.append(camera)
    if not timed and len(found) > 1:
        found.pop("no_video", None)
    code = next((c for c in _ADVICE if c in found), None)
    if code is None:
        return None
    names = ", ".join(camera_names.get(c, "a camera") for c in found[code]) or "the cameras"
    again = set(quick) & set(found[code] or quick)
    return _ADVICE[code].replace("{cameras}", names).replace("{whole}", _WHOLE if again else _NEXT)


def whole_helps(reasons, camera, timed):
    """Whether reading the whole video of a camera can solve what is wrong with its quick timing.

    Args:
        reasons: As in :func:`advice`.
        camera: The camera id.
        timed: Whether any camera has a timing. Then the beacon was on, and a camera that did not read its code in
            the few seconds looked at may read it in others.

    Returns:
        Whether that is the advice for the most important of its reasons and those of the whole capture.
    """
    codes = {_SAME_ADVICE.get(code, code) for owner, code in map(_code, reasons) if owner in (None, camera)}
    if timed:
        codes.discard("code_not_read")
    first = next((c for c in _ADVICE if c in codes), None)
    return first is not None and "{whole}" in _ADVICE[first]


#: Why one camera has no timing, by the code :func:`camera_problem` gives. ``{it}`` and ``{s}`` follow the number of
#: cameras, ``{beacon}`` is the word for what the capture was timed with.
PROBLEMS = {
    "code_not_read": "the code of the {beacon} could not be read",
    "beacon_not_still": "the {beacon} did not stay in one place",
    "beacon_not_seen_long_enough": "{it} saw the {beacon} too briefly",
    "contradiction": "the clock does not fit all of the video{s}",
    "ambiguous_time_domain": "the time stamps in the file{s} overlap",
    "none_timing": "{it} did not read the {beacon}",
    "insufficient_calibration": "{it} saw the {beacon} too briefly",
    "left_out": "the video{s} did not fit the others",
    "new_video": "the video{s} came after the timing",
}


def camera_problem(reasons, camera, *, analysed, left_out):
    """Why a camera of a timed capture has no timing.

    Args:
        reasons: Reason codes of the qualification.
        camera: The camera id.
        analysed: Whether the timing's record knows the camera.
        left_out: Ids of the cameras that were analysed but kept out of the timing.

    Returns:
        A code of :data:`PROBLEMS`, or "" when the record does not say.
    """
    codes = {_SAME_ADVICE.get(code, code) for owner, code in map(_code, reasons) if owner == camera}
    if camera in left_out:
        codes.add("left_out")
    elif not analysed:
        codes.add("new_video")
    return next((code for code in PROBLEMS if code in codes), "")


def problem_words(code, cameras, beacon=True):
    """A code of :func:`camera_problem` in words: "it saw the beacon too briefly"; "" for an unknown one.

    Args:
        code: The code.
        cameras: How many cameras it is said of.
        beacon: Whether the capture was timed with a beacon; else with a wand.
    """
    return PROBLEMS.get(code, "").format(it="it" if cameras == 1 else "they", s="" if cameras == 1 else "s",
                                         beacon="beacon" if beacon else "wand")


def survey_note(target):
    """What to know of the survey of a target.

    Args:
        target: The target document.

    Returns:
        One sentence if its survey was accepted over the normal limit of the LED error, else None.
    """
    _, found, rest = target.get("provenance", "").partition(ACCEPTED_SURVEY)
    return f"{ACCEPTED_SURVEY}{rest.split(';')[0]}." if found else None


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
