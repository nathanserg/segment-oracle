"""Prediction maths. No Strava or Streamlit code in here.

1. Hills: each segment becomes a flat-equivalent distance.
2. Conditions: reference times are converted to dry, smooth road times.
3. Level: log(time) = a + k * log(distance) is fitted to the references. k is
   pulled towards a standard fatigue exponent, so one reference is enough to
   get an answer and more references gradually take over.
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

# Extra time in percent. Rough starting guesses, editable in the app.
DEFAULT_CONDITIONS = {"trail": 8.0, "wet": 3.0, "technical": 12.0}


@dataclass
class Effort:
    flat_distance: float  # metres, flat-equivalent
    seconds: float
    slowdown: float = 1.0  # condition multiplier on the day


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


def predict(efforts, target_flat_distance, target_slowdown=1.0):
    if not efforts:
        raise ValueError("At least one reference is needed")
    # Centred on the target, so the intercept is the predicted log time.
    x = np.array([math.log(e.flat_distance / target_flat_distance) for e in efforts])
    y = np.array([math.log(e.seconds / e.slowdown) for e in efforts])
    n = len(efforts)

    def fit(variance):
        precision = np.array(
            [
                [n / variance, x.sum() / variance],
                [x.sum() / variance, (x**2).sum() / variance + 1 / FATIGUE_SD**2],
            ]
        )
        rhs = np.array(
            [y.sum() / variance, (x * y).sum() / variance + FATIGUE_EXPONENT / FATIGUE_SD**2]
        )
        covariance = np.linalg.inv(precision)
        return covariance @ rhs, covariance

    (a, k), _ = fit(NOISE_SD**2)
    residuals = float(((y - a - k * x) ** 2).sum())
    variance = (NOISE_WEIGHT * NOISE_SD**2 + residuals) / (NOISE_WEIGHT + n)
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
