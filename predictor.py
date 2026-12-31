"""Prediction maths. No Strava or Streamlit code in here.

1. Hills: each segment becomes a flat-equivalent distance.
2. Conditions: reference times are converted to dry, smooth road times.
3. Level: log(time) = a + k * log(distance) is fitted to the references. k is
   pulled towards a standard fatigue exponent, so one reference is enough to
   get an answer and more references gradually take over.
4. Climbs and descents: people are rarely equally good at both, so a climb is
   predicted mainly from climbs and a descent mainly from descents.
"""

import math
from dataclasses import dataclass

import numpy as np

FATIGUE_EXPONENT = 1.07  # Riegel-style exponent, used as the starting belief
FATIGUE_SD = 0.04  # how far your own exponent may plausibly be from it
NOISE_SD = 0.05  # typical error of one reference, about 5%
NOISE_WEIGHT = 4  # NOISE_SD counts as much as this many references
DOWNHILL_BENEFIT = 0.35  # share of the theoretical downhill saving kept
MAX_GRADE = 0.45  # range covered by the Minetti study
STREAM_STEP_M = 30  # altitude is resampled at this step to reduce noise
Z80 = 1.2816  # 80% interval
FULL_SLOPE = 0.04  # from this net grade, a segment is fully a climb or a descent
OPPOSITE_WEIGHT = 0.1  # what a descent counts for when predicting a climb
MIN_TO_CHECK = 3  # references needed before they can be checked on each other
MISFIT_ERROR = 0.2  # a misfit is off by at least about 20%...
MISFIT_SDS = 2  # ...and by this many times the expected spread

# Extra time in percent. Rough starting guesses, editable in the app.
DEFAULT_CONDITIONS = {"trail": 8.0, "wet": 3.0, "technical": 12.0}


@dataclass
class Effort:
    flat_distance: float  # metres, flat-equivalent
    seconds: float
    slowdown: float = 1.0  # condition multiplier on the day
    grade: float = 0.0  # net grade, 0.10 = 10% up


@dataclass
class Prediction:
    seconds: float
    low: float  # fast end of the 80% range
    high: float  # slow end
    log_sd: float
    exponent: float

    def chance_of_beating(self, seconds):
        z = (math.log(seconds) - math.log(self.seconds)) / self.log_sd
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def grade_factor(grade):
    """Energy cost at this grade (0.10 = 10%) relative to flat (Minetti 2002).

    Runners cannot use all of the theoretical downhill saving, so only part of
    it is kept.
    """
    i = max(-MAX_GRADE, min(MAX_GRADE, grade))
    cost = 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6
    factor = cost / 3.6
    if factor < 1:
        factor = 1 - DOWNHILL_BENEFIT * (1 - factor)
    return factor


def flat_distance(distance, gain=0.0, loss=0.0):
    """Flat-equivalent distance from totals, assuming one steepness throughout."""
    climb = gain + loss
    if climb <= 0:
        return distance
    steepness = climb / distance
    up = distance * gain / climb
    down = distance * loss / climb
    return up * grade_factor(steepness) + down * grade_factor(-steepness)


def flat_distance_from_profile(distances, altitudes, total_distance=None):
    """Flat-equivalent distance from an elevation profile."""
    d = np.asarray(distances, dtype=float)
    a = np.asarray(altitudes, dtype=float)
    if len(d) != len(a) or len(d) < 2 or d[-1] <= d[0]:
        raise ValueError("The elevation profile is empty or inconsistent")
    length = d[-1] - d[0]
    points = np.linspace(d[0], d[-1], max(1, round(length / STREAM_STEP_M)) + 1)
    heights = np.interp(points, d, a)
    step = points[1] - points[0]
    flat = sum(step * grade_factor(rise / step) for rise in np.diff(heights))
    return float(flat * (total_distance or length) / length)


def slowdown(trail, wet, technical, percents=None):
    """Combined multiplier for the conditions, 1.0 being dry smooth road."""
    percents = {**DEFAULT_CONDITIONS, **(percents or {})}
    result = 1.0
    for name, active in (("trail", trail), ("wet", wet), ("technical", technical)):
        if active:
            result *= 1 + percents[name] / 100
    return result


def similarity(grade, other):
    """1 for two climbs or two descents, OPPOSITE_WEIGHT for one of each.

    Flat segments sit halfway, so there is no jump between the groups.
    """

    def side(g):
        return max(-1.0, min(1.0, g / FULL_SLOPE))

    return OPPOSITE_WEIGHT ** (abs(side(grade) - side(other)) / 2)


def predict(efforts, target_flat_distance, target_slowdown=1.0, target_grade=0.0):
    if not efforts:
        raise ValueError("At least one reference is needed")
    # Centred on the target, so the intercept is the predicted log time.
    x = np.array([math.log(e.flat_distance / target_flat_distance) for e in efforts])
    y = np.array([math.log(e.seconds / e.slowdown) for e in efforts])
    w = np.array([similarity(target_grade, e.grade) for e in efforts])

    def fit(variance):
        precision = np.array(
            [
                [w.sum() / variance, (w * x).sum() / variance],
                [(w * x).sum() / variance, (w * x**2).sum() / variance + 1 / FATIGUE_SD**2],
            ]
        )
        rhs = np.array(
            [
                (w * y).sum() / variance,
                (w * x * y).sum() / variance + FATIGUE_EXPONENT / FATIGUE_SD**2,
            ]
        )
        covariance = np.linalg.inv(precision)
        return covariance @ rhs, covariance

    (a, k), _ = fit(NOISE_SD**2)
    residuals = float((w * (y - a - k * x) ** 2).sum())
    variance = (NOISE_WEIGHT * NOISE_SD**2 + residuals) / (NOISE_WEIGHT + w.sum())
    (a, k), covariance = fit(variance)

    log_sd = math.sqrt(covariance[0, 0] + variance)
    seconds = math.exp(a) * target_slowdown
    return Prediction(
        seconds=seconds,
        low=seconds * math.exp(-Z80 * log_sd),
        high=seconds * math.exp(Z80 * log_sd),
        log_sd=log_sd,
        exponent=float(k),
    )


@dataclass
class Check:
    predicted: float  # seconds, from the other references only
    error: float  # 0.10 = predicted 10% slower than reality
    fits: bool = True


def _check_one(efforts, i):
    """Predict reference i from the others. Returns (prediction, log error)."""
    e = efforts[i]
    others = efforts[:i] + efforts[i + 1 :]
    result = predict(others, e.flat_distance, e.slowdown, e.grade)
    return result, math.log(result.seconds / e.seconds)


def check_references(efforts):
    """Hide each reference in turn and predict it from the others.

    Misfits are searched one at a time, worst first, because one bad reference
    also makes the good ones around it look wrong.
    """
    if len(efforts) < MIN_TO_CHECK:
        return []
    checks = []
    for i, effort in enumerate(efforts):
        result, _ = _check_one(efforts, i)
        checks.append(Check(result.seconds, result.seconds / effort.seconds - 1))

    kept = list(range(len(efforts)))
    while len(kept) > MIN_TO_CHECK:
        group = [efforts[i] for i in kept]
        worst, worst_score = None, 0.0
        for position in range(len(group)):
            result, error = _check_one(group, position)
            score = abs(error) / result.log_sd
            if abs(error) > MISFIT_ERROR and score > max(MISFIT_SDS, worst_score):
                worst, worst_score = position, score
        if worst is None:
            break
        checks[kept.pop(worst)].fits = False
    return checks


def parse_time(text):
    """'5:30', '1:02:03', '45' or '45s' to seconds."""
    cleaned = str(text).strip().lower().removesuffix("s").strip()
    parts = cleaned.split(":")
    if not 1 <= len(parts) <= 3 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ValueError(f"'{text}' is not a time. Use a format like 5:30")
    if any(int(p) > 59 for p in parts[1:]):
        raise ValueError(f"'{text}' is not a time. Use a format like 5:30")
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    if seconds == 0:
        raise ValueError("The time must be more than zero")
    return seconds


def format_time(seconds):
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
