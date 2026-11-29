import numpy as np
import pytest

from vocal_decoder.compare import BLEND_RATIOS, blend
from vocal_decoder.match_quality import Bracket, match_file, pq_brackets, refine_pq


def test_search_uses_physical_audio_and_the_lowest_crossing():
    calls = []
    def measure(ratio):
        calls.append(ratio)
        return (ratio-.32)**2
    result = match_file(.01, measure)
    selected = result["selected"]
    assert len(result["crossings"]) == 2 and selected["ratio"] < .32
    assert selected["qualified"] and abs(measure(selected["ratio"]) - .01) <= .001
    assert len(set(calls[:-1])) == len(calls)-1 == result["physical_blends_scored"]


def test_no_crossing_and_exact_plateau_endpoints():
    assert match_file(3., lambda ratio: ratio)["selected"] is None
    nodes = [1. if r in (.2,.25) else 0. for r in BLEND_RATIOS]
    assert [b.initial for b in pq_brackets(1., nodes)] == [.2,.25]
    assert match_file(3., lambda r:r)["grid_position"] == "above"


def test_registered_bracket_can_disagree_with_actual_measurements():
    old = Bracket(.4,.5,.475)
    lost = refine_pq(6., old, lambda r: 5.+r)
    assert not lost["qualified"] and lost["reason"] == "no_observed_sign_change"
    refined = refine_pq(.4513, old, lambda r: r, tolerance=.0001)
    assert refined["qualified"] and refined["reason"] == "bisection_within_tolerance"
    assert all(old.low <= t["ratio"] <= old.high for t in refined["trials"])
    limited = refine_pq(.4513, old, lambda r: r, tolerance=1e-12, iterations=1)
    assert not limited["qualified"] and limited["reason"] == "bisection_limit"


def test_endpoints_preserve_a_negative_zero_sample_and_reject_missing_pq():
    x = np.array([[-0., 0.]], dtype=np.float32)
    s = -x
    assert blend(x,s,0).tobytes() == s.tobytes()
    assert blend(x,s,1).tobytes() == x.tobytes()
    with pytest.raises(ValueError):
        match_file(5., lambda r: float("nan"))
