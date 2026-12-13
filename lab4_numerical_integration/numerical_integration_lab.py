#!/usr/bin/env python3
"""Численное интегрирование. Задачи VII.9.5(а), VII.9.8(а), VII.9.10(а).

Для расчётов достаточно стандартной библиотеки Python 3.10+.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from math import fsum, isfinite, pi, sin, sqrt
from pathlib import Path
from random import Random
from typing import Callable


RESULT_PATH = Path(__file__).resolve().parent / "numerical_integration_results" / "results.json"
Function = Callable[[float], float]


def _check_interval(a: float, b: float) -> None:
    if not (isfinite(a) and isfinite(b)):
        raise ValueError("The integration bounds must be finite")


def _check_count(n: int, name: str = "n") -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{name} must be a positive integer")


def _value(f: Function, x: float) -> float:
    value = float(f(x))
    if not isfinite(value):
        raise ValueError(f"The integrand is not finite at x={x!r}")
    return value


def rectangles(f: Function, a: float, b: float, n: int, *, position: str = "mid") -> float:
    """Composite rectangle rule. position is left, mid or right."""
    _check_interval(a, b)
    _check_count(n)
    offsets = {"left": 0.0, "mid": 0.5, "right": 1.0}
    if position not in offsets:
        raise ValueError("position must be 'left', 'mid' or 'right'")
    h = (b - a) / n
    offset = offsets[position]
    return h * fsum(_value(f, a + (i + offset) * h) for i in range(n))


def trapezoids(f: Function, a: float, b: float, n: int) -> float:
    """Composite trapezoid rule with n subintervals."""
    _check_interval(a, b)
    _check_count(n)
    h = (b - a) / n
    middle = fsum(_value(f, a + i * h) for i in range(1, n))
    return h * (0.5 * _value(f, a) + middle + 0.5 * _value(f, b))


def simpson(f: Function, a: float, b: float, n: int) -> float:
    """Composite Simpson rule. n is the (even) number of subintervals."""
    _check_interval(a, b)
    _check_count(n)
    if n % 2:
        raise ValueError("Simpson's rule requires an even n")
    h = (b - a) / n
    odd = fsum(_value(f, a + i * h) for i in range(1, n, 2))
    even = fsum(_value(f, a + i * h) for i in range(2, n, 2))
    return h * (_value(f, a) + 4.0 * odd + 2.0 * even + _value(f, b)) / 3.0


def gauss_nodes_weights(points: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Gauss-Legendre rule on [-1, 1], for 2, 3 or 4 points."""
    if points == 2:
        x = 1.0 / sqrt(3.0)
        return (-x, x), (1.0, 1.0)
    if points == 3:
        x = sqrt(3.0 / 5.0)
        return (-x, 0.0, x), (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
    if points == 4:
        outer = sqrt((3.0 + 2.0 * sqrt(6.0 / 5.0)) / 7.0)
        inner = sqrt((3.0 - 2.0 * sqrt(6.0 / 5.0)) / 7.0)
        w_outer = (18.0 - sqrt(30.0)) / 36.0
        w_inner = (18.0 + sqrt(30.0)) / 36.0
        return (-outer, -inner, inner, outer), (w_outer, w_inner, w_inner, w_outer)
    raise ValueError("points must be 2, 3 or 4")


def gauss_legendre(
    f: Function, a: float, b: float, points: int, *, panels: int = 1
) -> float:
    """Apply a Gauss-Legendre rule separately on each of `panels` intervals."""
    _check_interval(a, b)
    _check_count(panels, "panels")
    nodes, weights = gauss_nodes_weights(points)
    h = (b - a) / panels
    terms = []
    for j in range(panels):
        left = a + j * h
        center = left + 0.5 * h
        half = 0.5 * h
        terms.append(half * fsum(w * _value(f, center + half * x)
                                  for x, w in zip(nodes, weights)))
    return fsum(terms)


@dataclass(frozen=True)
class MonteCarloResult:
    estimate: float
    standard_error: float
    samples: int


def monte_carlo(
    f: Function, a: float, b: float, samples: int, *, seed: int | None = None
) -> MonteCarloResult:
    """Uniform Monte Carlo estimate and estimated standard error."""
    _check_interval(a, b)
    _check_count(samples, "samples")
    if samples < 2:
        raise ValueError("At least two samples are needed to estimate uncertainty")
    rng = Random(seed)
    mean = 0.0
    m2 = 0.0
    for i in range(1, samples + 1):
        y = _value(f, a + (b - a) * rng.random())
        delta = y - mean
        mean += delta / i
        m2 += delta * (y - mean)
    width = b - a
    return MonteCarloResult(
        estimate=width * mean,
        standard_error=abs(width) * sqrt(m2 / ((samples - 1) * samples)),
        samples=samples,
    )


TASK_9_5_A_X = tuple(i / 4.0 for i in range(9))
TASK_9_5_A_Y = (
    1.000000, 0.989616, 0.958851, 0.908852, 0.841471,
    0.759188, 0.664997, 0.562278, 0.454649,
)


@dataclass(frozen=True)
class NaturalCubicSpline:
    x: tuple[float, ...]
    y: tuple[float, ...]
    second: tuple[float, ...]

    @classmethod
    def from_data(cls, x, y) -> "NaturalCubicSpline":
        x = tuple(float(v) for v in x)
        y = tuple(float(v) for v in y)
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("x and y must have the same length of at least two")
        if not all(isfinite(v) for v in x + y):
            raise ValueError("table values must be finite")
        h = [x[i + 1] - x[i] for i in range(len(x) - 1)]
        if any(v <= 0.0 for v in h):
            raise ValueError("x must be strictly increasing")
        n = len(x)
        if n == 2:
            return cls(x, y, (0.0, 0.0))

        # Natural end conditions: S''(x_0) = S''(x_N) = 0.
        lower = [h[i - 1] for i in range(2, n - 1)]
        diag = [2.0 * (h[i - 1] + h[i]) for i in range(1, n - 1)]
        upper = [h[i] for i in range(1, n - 2)]
        rhs = [6.0 * ((y[i + 1] - y[i]) / h[i]
                      - (y[i] - y[i - 1]) / h[i - 1]) for i in range(1, n - 1)]
        for i in range(1, n - 2):
            factor = lower[i - 1] / diag[i - 1]
            diag[i] -= factor * upper[i - 1]
            rhs[i] -= factor * rhs[i - 1]
        inner = [0.0] * (n - 2)
        inner[-1] = rhs[-1] / diag[-1]
        for i in range(n - 4, -1, -1):
            inner[i] = (rhs[i] - upper[i] * inner[i + 1]) / diag[i]
        return cls(x, y, (0.0, *inner, 0.0))

    def __call__(self, value: float) -> float:
        value = float(value)
        if not self.x[0] <= value <= self.x[-1]:
            raise ValueError("spline cannot be evaluated outside the table interval")
        i = min(bisect_right(self.x, value) - 1, len(self.x) - 2)
        h = self.x[i + 1] - self.x[i]
        a = (self.x[i + 1] - value) / h
        b = (value - self.x[i]) / h
        return (a * self.y[i] + b * self.y[i + 1]
                + h * h / 6.0 * ((a**3 - a) * self.second[i]
                                 + (b**3 - b) * self.second[i + 1]))

    def integral(self) -> float:
        """Integrate the piecewise cubic exactly, interval by interval."""
        return fsum(
            (self.x[i + 1] - self.x[i]) * (self.y[i] + self.y[i + 1]) / 2.0
            - (self.x[i + 1] - self.x[i])**3
            * (self.second[i] + self.second[i + 1]) / 24.0
            for i in range(len(self.x) - 1)
        )


def tabulated_trapezoid(x, y, stride: int = 1) -> float:
    x, y = tuple(x), tuple(y)
    if stride < 1 or (len(x) - 1) % stride:
        raise ValueError("stride must divide the number of table intervals")
    nodes = range(0, len(x), stride)
    return fsum((x[j] - x[i]) * (y[i] + y[j]) / 2.0
                for i, j in zip(nodes, list(nodes)[1:]))


def tabulated_simpson(x, y, stride: int = 1) -> float:
    x, y = tuple(x), tuple(y)
    if stride < 1 or (len(x) - 1) % (2 * stride):
        raise ValueError("Simpson requires an even number of table intervals")
    result = []
    for i in range(0, len(x) - 1, 2 * stride):
        middle, right = i + stride, i + 2 * stride
        h = x[middle] - x[i]
        if abs(x[right] - x[middle] - h) > 1e-12:
            raise ValueError("Simpson requires equal spacing in each pair")
        result.append(h / 3.0 * (y[i] + 4.0 * y[middle] + y[right]))
    return fsum(result)


def tabulated_midpoint(x, y, stride: int = 2) -> float:
    x, y = tuple(x), tuple(y)
    if stride < 2 or stride % 2 or (len(x) - 1) % stride:
        raise ValueError("midpoints must be present in the table")
    return fsum((x[i + stride] - x[i]) * y[i + stride // 2]
                for i in range(0, len(x) - 1, stride))


def calculate() -> dict:
    x, y = TASK_9_5_A_X, TASK_9_5_A_Y
    spline = NaturalCubicSpline.from_data(x, y)
    t_coarse = tabulated_trapezoid(x, y, stride=2)
    t_fine = tabulated_trapezoid(x, y, stride=1)
    t_runge = t_fine + (t_fine - t_coarse) / 3.0
    s_coarse = tabulated_simpson(x, y, stride=2)
    s_fine = tabulated_simpson(x, y, stride=1)
    main = {
        "task": "VII.9.5(a)",
        "source": "Tabulated values on printed page 195, PDF page 196",
        "x": x,
        "y": y,
        "left_rectangles_h_0_25": rectangles(spline, 0.0, 2.0, 8,
                                              position="left"),
        "right_rectangles_h_0_25": rectangles(spline, 0.0, 2.0, 8,
                                               position="right"),
        "midpoint_h_0_5": tabulated_midpoint(x, y, stride=2),
        "trapezoid_h_0_5": t_coarse,
        "trapezoid_h_0_25": t_fine,
        "trapezoid_runge_p2": t_runge,
        "trapezoid_runge_error_estimate": abs(t_fine - t_coarse) / 3.0,
        "simpson_h_0_5": s_coarse,
        "simpson_h_0_25": s_fine,
        "simpson_runge_p4": s_fine + (s_fine - s_coarse) / 15.0,
        "simpson_runge_error_estimate": abs(s_fine - s_coarse) / 15.0,
        "runge_minus_simpson": t_runge - s_fine,
        "spline_integral": spline.integral(),
        "gauss_on_spline": {
            str(points): [
                {"panels": panels,
                 "value": gauss_legendre(spline, 0.0, 2.0, points, panels=panels)}
                for panels in (1, 2, 4, 8)
            ]
            for points in (2, 3, 4)
        },
    }

    # VII.9.8(a): integral 1/[(1+x)*sqrt(x)] dx, x in [0,1].
    # x=t^2 removes the endpoint singularity: g(t)=2/(1+t^2).
    transformed = lambda t: 2.0 / (1.0 + t * t)
    singular = {
        "task": "VII.9.8(a)",
        "original": "integral_0^1 dx / ((1+x)*sqrt(x))",
        "substitution": "x=t^2; integral_0^1 2/(1+t^2) dt",
        "exact": pi / 2.0,
        "direct_midpoint": [
            {"n": n, "value": rectangles(
                lambda v: 1.0 / ((1.0 + v) * sqrt(v)), 0.0, 1.0, n)}
            for n in (16, 64, 256, 1024)
        ],
        "transformed_simpson": [
            {"n": n, "value": simpson(transformed, 0.0, 1.0, n)}
            for n in (4, 8, 16, 32)
        ],
        "transformed_gauss": {
            str(points): [
                {"panels": panels,
                 "value": gauss_legendre(transformed, 0.0, 1.0,
                                          points, panels=panels)}
                for panels in (1, 2, 4)
            ]
            for points in (2, 3, 4)
        },
    }

    # VII.9.10(a): rapidly oscillatory, with a numerical reference checked
    # by doubling the number of Gauss-4 panels.
    oscillatory_f = lambda v: sin(100.0 * v) / (1.0 + v)
    reference_4096 = gauss_legendre(oscillatory_f, 0.0, 1.0, 4, panels=4096)
    reference_8192 = gauss_legendre(oscillatory_f, 0.0, 1.0, 4, panels=8192)
    independent_simpson = simpson(oscillatory_f, 0.0, 1.0, 65536)
    oscillatory = {
        "task": "VII.9.10(a)",
        "integral": "integral_0^1 sin(100*x)/(1+x) dx",
        "target_accuracy": 1e-6,
        "reference_gauss4_4096": reference_4096,
        "reference_gauss4_8192": reference_8192,
        "reference_difference": abs(reference_8192 - reference_4096),
        "independent_simpson_65536": independent_simpson,
        "gauss4": [
            {"panels": n, "value": gauss_legendre(oscillatory_f, 0.0, 1.0, 4, panels=n)}
            for n in (4, 8, 16, 32, 64, 128)
        ],
        "simpson": [
            {"n": n, "value": simpson(oscillatory_f, 0.0, 1.0, n)}
            for n in (32, 64, 128, 256, 512)
        ],
    }

    mc = {
        "target": "integral of the spline reconstructed from VII.9.5(a)",
        "spline_integral": spline.integral(),
        "runs": [
            vars(monte_carlo(spline, 0.0, 2.0, n, seed=2026))
            for n in (1000, 10000, 100000)
        ],
    }
    return {"mandatory": main, "singular": singular,
            "oscillatory": oscillatory, "monte_carlo": mc}


if __name__ == "__main__":
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result = calculate()
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    main = result["mandatory"]
    print(f"VII.9.5(a): T_0.25={main['trapezoid_h_0_25']:.9f}, "
          f"Runge={main['trapezoid_runge_p2']:.9f}, "
          f"Simpson={main['simpson_h_0_25']:.9f}")
    print(f"VII.9.8(a): transformed Simpson n=32 = "
          f"{result['singular']['transformed_simpson'][-1]['value']:.9f}")
    print(f"VII.9.10(a): reference = {result['oscillatory']['reference_gauss4_8192']:.9f}")
    print(f"Saved: {RESULT_PATH}")
