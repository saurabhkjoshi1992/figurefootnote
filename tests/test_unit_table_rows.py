import pytest

from figurefootnote.api.app import table_rows

pytestmark = pytest.mark.unit


def cell(r, c, text, rs=1, cs=1, header=False):
    return {
        "r": r,
        "c": c,
        "rs": rs,
        "cs": cs,
        "text": text,
        "column_header": header,
        "row_header": False,
        "row_section": False,
    }


def test_sparse_rows_keep_column_positions_and_spans():
    payload = {
        "num_rows": 3,
        "num_cols": 3,
        "cells": [
            cell(0, 0, "Model", header=True),
            cell(0, 1, "BLEU", cs=2, header=True),  # spans columns 1-2
            cell(1, 0, "A"),
            cell(1, 2, "39.2"),  # column 1 empty: no cell emitted by the parser
            cell(2, 0, "B", rs=1),
            cell(2, 1, "24.6"),
            cell(2, 2, "39.9"),
        ],
    }
    rows = table_rows(payload)
    assert [[c["text"] for c in row] for row in rows] == [
        ["Model", "BLEU"],
        ["A", "", "39.2"],
        ["B", "24.6", "39.9"],
    ]
    assert sum(c["cs"] for c in rows[0]) == 3
