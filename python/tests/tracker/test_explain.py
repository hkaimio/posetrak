# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from posetrak.tracker.explain import TOPICS, parse_explain


def test_parse_explain_is_canonical():
    assert parse_explain(None) is None
    assert parse_explain("") is None
    assert parse_explain(" dots , dots") == "dots"
    assert parse_explain("all") == ",".join(sorted(TOPICS))


def test_parse_explain_names_the_known_topics_for_an_unknown_one():
    with pytest.raises(ValueError, match=r"unknown explain topic hands; known topics: all, dots"):
        parse_explain("dots,hands")
