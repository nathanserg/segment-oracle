import pytest

import predictor as p


def test_flat_is_neutral():
    assert p.grade_factor(0) == 1
    assert p.flat_distance(1000) == 1000


def test_uphill_costs_more_and_downhill_saves_less_than_theory():
    assert p.grade_factor(0.10) == pytest.approx(1.66, abs=0.02)
    assert 0.75 < p.grade_factor(-0.10) < 1


def test_profile_matches_totals_on_constant_climb():
    profile = p.flat_distance_from_profile([0, 500, 1000], [0, 50, 100])
    assert profile == pytest.approx(p.flat_distance(1000, gain=100))


def test_profile_is_scaled_to_official_distance():
    assert p.flat_distance_from_profile([0, 990], [5, 5], 1000) == pytest.approx(1000)


def test_bad_profile_is_rejected():
    with pytest.raises(ValueError):
        p.flat_distance_from_profile([0], [1])


def test_same_segment_returns_reference_time():
    assert p.predict([p.Effort(1000, 240)], 1000).seconds == pytest.approx(240)


def test_single_reference_uses_standard_exponent():
    result = p.predict([p.Effort(1000, 240)], 2000)
    assert result.seconds == pytest.approx(240 * 2**p.FATIGUE_EXPONENT)


def test_many_references_move_the_exponent():
    refs = [p.Effort(d, 0.12 * d**1.12) for d in (400, 800, 1500, 3000, 6000, 10000)]
    assert 1.09 < p.predict(refs, 2000).exponent < 1.12


def test_conditions_cancel_when_identical():
    s = p.slowdown(True, True, False)
    assert p.predict([p.Effort(1000, 240, s)], 1000, s).seconds == pytest.approx(240)


def test_dry_road_reference_is_slower_on_technical_trail():
    s = p.slowdown(True, False, True, {"trail": 10, "technical": 20})
    assert s == pytest.approx(1.32)
    assert p.predict([p.Effort(1000, 240)], 1000, s).seconds == pytest.approx(240 * 1.32)


def test_range_widens_away_from_references():
    refs = [p.Effort(1000, 240), p.Effort(1200, 295)]
    assert p.predict(refs, 10000).log_sd > p.predict(refs, 1100).log_sd


def test_more_consistent_references_narrow_the_range():
    one = p.predict([p.Effort(1000, 240)], 1000)
    five = p.predict([p.Effort(1000, 240)] * 5, 1000)
    assert five.log_sd < one.log_sd


def test_chance_is_half_at_predicted_time():
    result = p.predict([p.Effort(1000, 240)], 1000)
    assert result.chance_of_beating(240) == pytest.approx(0.5)
    assert result.chance_of_beating(200) < 0.05
    assert result.chance_of_beating(result.high) == pytest.approx(0.9, abs=0.001)


def test_no_references():
    with pytest.raises(ValueError):
        p.predict([], 1000)


@pytest.mark.parametrize("text,seconds", [("5:30", 330), ("1:02:03", 3723), ("45s", 45), (" 45 ", 45)])
def test_parse_time(text, seconds):
    assert p.parse_time(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "5:75", "0:00", "1:2:3:4", "-5:30"])
def test_parse_time_rejects(text):
    with pytest.raises(ValueError):
        p.parse_time(text)


def test_format_time():
    assert p.format_time(59.7) == "1:00"
    assert p.format_time(3723) == "1:02:03"
