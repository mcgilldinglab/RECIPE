"""Pausing options added for review PR #7 L8: defaults reproduce the original computation; 1-based conversion and read filter."""
import pandas as pd

from recipe.pausing import _pause_records_for_row


class _FakeBam:
    def __init__(self):
        self.calls = []

    def count(self, reference, start, end, read_callback="nofilter"):
        self.calls.append((start, end, read_callback))
        return 1


ROW = pd.Series({"protein": "P1", "seqnames": "1", "Start": "1001", "End": "1300", "Length": 300})


def _run(**kw):
    bam = _FakeBam()
    recs, _ = _pause_records_for_row(ROW, bam, "protein", "seqnames", "Start", "End", "Length", 60, 60, 3, 3, "length", **kw)
    return bam.calls, recs


def test_default_reproduces_original_windows():
    calls, recs = _run()
    assert calls[0] == (1061, 1064, "nofilter") and recs[0]["Position"] == 1061


def test_one_based_start_shifts_window_by_one_and_keeps_annotation_positions():
    calls, recs = _run(one_based_start=True, read_filter="all")
    assert calls[0] == (1060, 1063, "all") and recs[0]["Position"] == 1061
