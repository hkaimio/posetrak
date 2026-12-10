# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Why a wand timing is or is not selectable, in words with what to do."""

_CAPTURE = {
    "at_least_three_requested_cameras_required":
        "Fewer than three cameras were analysed. Analyse at least three together.",
    "no_common_observed_span":
        "There is no stretch of the take where all cameras read the wand at once. Leave out "
        "the camera that sees it least, or record a take where all cameras see it.",
    "incompatible_emission_epoch_or_reference":
        "The cameras do not follow the same run of the wand. Analyse files of one take.",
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
}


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
            text = f"{camera}: {what}" if what else f"{camera}: {':'.join(rest)}"
        else:
            text = code
        if text not in lines:
            lines.append(text)
    return lines
