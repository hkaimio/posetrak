# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
from posetrak.sync.qualification_text import explain


def test_reasons_name_the_camera_and_say_what_to_do():
    lines = explain(
        ["held_out_refit_comparison_graph_disconnected", "held_out_comparison_graph_disconnected",
         "c1:domain0:local_rejection", "c2:not_fine_decoded", "something_new"],
        {"c1": "gopro 1", "c2": "gopro 2"})

    assert len(lines) == 4  # the two disconnected graphs have one remedy
    assert "check windows" in lines[0]
    assert lines[1].startswith("gopro 1: some frames")
    assert lines[2].startswith("gopro 2: ") and "leave it out" in lines[2]
    assert lines[3] == "something_new"
