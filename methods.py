"""Derivative-free one-dimensional search methods for laboratory work 2.

Every method evaluates endpoints first, caches repeated evaluations and
reserves at most one call for the final midpoint. Algorithms use no library
optimizers. Histories record every formed interval and its trial points.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, nextafter, sqrt
from typing import Callable


class TooManyNodes(ValueError):
    def __init__(self, nodes: int):
        self.nodes = nodes
        super().__init__(f"grid requires {nodes} nodes")


@dataclass
class SearchResult:
    x: float
    fx: float
    interval: tuple[float, float]
    iterations: int
    nf: int
    reason: str
    history: list[dict]

    @property
    def length(self) -> float:
        return self.interval[1] - self.interval[0]


class Evaluator:
    def __init__(self, function: Callable[[float], float], budget: int | None):
        if budget is not None and budget < 3:
            raise ValueError("budget must be at least 3")
        self.function = function
        self.budget = budget
        self.values: dict[float, float] = {}
        self.nf = 0

    def can(self, points: tuple[float, ...], *, reserve_final: bool = True) -> bool:
        if self.budget is None:
            return True
        missing = len(set(points) - self.values.keys())
        return self.nf + missing + int(reserve_final) <= self.budget

    def value(self, point: float) -> float:
        if point not in self.values:
            if self.budget is not None and self.nf >= self.budget:
                raise RuntimeError("evaluation budget exhausted")
            self.values[point] = float(self.function(point))
            self.nf += 1
        return self.values[point]


def _start(function, a: float, b: float, budget: int | None):
    if not (isfinite(a) and isfinite(b) and a < b):
        raise ValueError("finite a < b required")
    evaluator = Evaluator(function, budget)
    evaluator.value(a)
    evaluator.value(b)
    return evaluator, [{"a": a, "b": b, "c": None, "d": None, "step": "start"}]


def _finish(evaluator: Evaluator, a: float, b: float, iterations: int,
            reason: str, history: list[dict]) -> SearchResult:
    x = a + (b - a) / 2
    if not (a <= x <= b):
        raise AssertionError("midpoint outside interval")
    fx = evaluator.value(x)
    history.append({"a": a, "b": b, "c": x, "d": None, "step": "finish"})
    return SearchResult(x, fx, (a, b), iterations, evaluator.nf, reason, history)


def grid_search(function, a: float, b: float, epsilon: float | None = None,
                *, budget: int | None = None, node_limit: int = 100_000) -> SearchResult:
    if epsilon is None and budget is None:
        raise ValueError("epsilon or budget required")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if epsilon is not None:
        intervals = max(1, ceil((b - a) / epsilon))
        if intervals + 1 > node_limit:
            raise TooManyNodes(intervals + 1)
    else:
        intervals = budget - 2  # endpoints + interior nodes + one final
    if budget is not None:
        intervals = min(intervals, budget - 2)
    evaluator, history = _start(function, a, b, budget)
    best_index, best_value = 0, evaluator.value(a)
    for i in range(1, intervals + 1):
        x = a + (b - a) * i / intervals
        if i != intervals and not evaluator.can((x,)):
            break
        value = evaluator.value(x)
        history.append({"a": a, "b": b, "c": x, "d": None, "step": "grid"})
        if value < best_value:
            best_index, best_value = i, value
    left = a + (b - a) * max(0, best_index - 1) / intervals
    right = a + (b - a) * min(intervals, best_index + 1) / intervals
    reason = ("accuracy" if epsilon is not None and
              right - left <= 2 * epsilon * (1 + 1e-12) else "budget")
    return _finish(evaluator, left, right, intervals + 1, reason, history)


def dichotomy(function, a: float, b: float, epsilon: float | None = None,
              *, delta: float | None = None, budget: int | None = None,
              max_iterations: int = 1000) -> SearchResult:
    if epsilon is None and budget is None:
        raise ValueError("epsilon or budget required")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if delta is None:
        delta = (epsilon if epsilon is not None else (b-a)/1000) / 4
    if not 0 < delta < (b-a)/2:
        raise ValueError("delta must lie between 0 and half the interval")
    evaluator, history = _start(function, a, b, budget)
    iterations = 0
    reason = "limit"
    while iterations < max_iterations:
        length = b - a
        if epsilon is not None and length <= 2 * epsilon:
            reason = "accuracy"
            break
        midpoint = a + length / 2
        c, d = midpoint - delta, midpoint + delta
        if not (a < c < d < b):
            reason = "rounding" if c == d or c <= a or d >= b else "limit"
            break
        if not evaluator.can((c, d)):
            reason = "budget"
            break
        fc, fd = evaluator.value(c), evaluator.value(d)
        if fc <= fd:
            b = d
        else:
            a = c
        iterations += 1
        history.append({"a": a, "b": b, "c": c, "d": d,
                        "fc": fc, "fd": fd, "step": "dichotomy"})
    return _finish(evaluator, a, b, iterations, reason, history)


def golden_section(function, a: float, b: float, epsilon: float | None = None,
                   *, budget: int | None = None,
                   max_iterations: int = 1000) -> SearchResult:
    if epsilon is None and budget is None:
        raise ValueError("epsilon or budget required")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    evaluator, history = _start(function, a, b, budget)
    ratio = (sqrt(5) - 1) / 2
    c, d = b - ratio * (b-a), a + ratio * (b-a)
    iterations = 0
    reason = "limit"
    while iterations < max_iterations:
        if epsilon is not None and b-a <= 2*epsilon:
            reason = "accuracy"
            break
        if not (a < c < d < b):
            reason = "rounding"
            break
        if not evaluator.can((c,d)):
            reason = "budget"
            break
        fc, fd = evaluator.value(c), evaluator.value(d)
        trial_c, trial_d = c, d
        old_a, old_b = a, b
        if fc <= fd:
            b, d = d, c
            c = b - ratio*(b-a)
        else:
            a, c = c, d
            d = a + ratio*(b-a)
        iterations += 1
        history.append({"a": a, "b": b, "c": trial_c, "d": trial_d,
                        "fc": fc, "fd": fd, "step": "golden",
                        "old_a": old_a, "old_b": old_b})
    return _finish(evaluator, a, b, iterations, reason, history)


def fibonacci_search(function, a: float, b: float, epsilon: float | None = None,
                     *, budget: int | None = None) -> SearchResult:
    if epsilon is None and budget is None:
        raise ValueError("epsilon or budget required")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    target = (b-a)/epsilon if epsilon is not None else None
    fib = [0,1,1]
    while ((target is not None and fib[-1] < target) or
           (target is None and len(fib)-1 < budget-2)) and len(fib) < 1000:
        fib.append(fib[-1]+fib[-2])
    m = max(4, len(fib)-1)
    if budget is not None:
        m = min(m, budget-2)
        if m < 4:
            raise ValueError("Fibonacci search needs budget >= 6")
    while len(fib) <= m:
        fib.append(fib[-1]+fib[-2])
    evaluator, history = _start(function, a, b, budget)
    c = a + fib[m-2]/fib[m]*(b-a)
    d = a + fib[m-1]/fib[m]*(b-a)
    iterations = 0
    reason = "budget" if budget is not None else "limit"
    while m >= 3:
        if epsilon is not None and b-a <= 2*epsilon:
            reason = "accuracy"
            break
        if not (a < c < d < b):
            reason = "rounding"
            break
        if not evaluator.can((c,d)):
            reason = "budget"
            break
        fc, fd = evaluator.value(c), evaluator.value(d)
        trial_c, trial_d, trial_m = c, d, m
        if fc <= fd:
            b = d
            d = c  # Reuse f(c) exactly, including its floating-point coordinate.
            m -= 1
            if m >= 3:
                c = a + fib[m-2]/fib[m]*(b-a)
                if m == 3:
                    c = nextafter(d, a)
        else:
            a = c
            c = d  # Reuse f(d) exactly.
            m -= 1
            if m >= 3:
                d = a + fib[m-1]/fib[m]*(b-a)
                if m == 3:
                    d = nextafter(c, b)
        iterations += 1
        history.append({"a": a, "b": b, "c": trial_c, "d": trial_d,
                        "fc": fc, "fd": fd, "step": "fibonacci", "m": trial_m})
    if epsilon is not None and b-a <= 2*epsilon:
        reason = "accuracy"
    return _finish(evaluator, a, b, iterations, reason, history)


def _parabolic_vertex(x: float, fx: float, w: float, fw: float,
                      v: float, fv: float) -> float | None:
    """Vertex of the interpolating quadratic, obtained by completing square."""
    if len({x,w,v}) < 3:
        return None
    r = (x-w)*(fx-fv)
    q = (x-v)*(fx-fw)
    denominator = 2*(q-r)
    if denominator == 0:
        return None
    candidate = x - ((x-v)*q-(x-w)*r)/denominator
    return candidate if isfinite(candidate) else None


def brent_search(function, a: float, b: float, epsilon: float | None = None,
                 *, budget: int | None = None,
                 max_iterations: int = 1000) -> SearchResult:
    if epsilon is None and budget is None:
        raise ValueError("epsilon or budget required")
    if epsilon is not None and epsilon <= 0:
        raise ValueError("epsilon must be positive")
    evaluator, history = _start(function, a, b, budget)
    x = w = v = a + (b-a)/2
    if not evaluator.can((x,)):
        return _finish(evaluator, a, b, 0, "budget", history)
    fx = fw = fv = evaluator.value(x)
    previous_step = b-a
    iterations = 0
    reason = "limit"
    golden_ratio = (3-sqrt(5))/2
    while iterations < max_iterations:
        length = b-a
        if epsilon is not None and length <= 2*epsilon:
            reason = "accuracy"
            break
        tol = max(1e-14*abs(x), 1e-15)
        candidate = _parabolic_vertex(x, fx, w, fw, v, fv)
        use_parabola = (candidate is not None and
                        a+tol < candidate < b-tol and
                        abs(candidate-x) < 0.5*previous_step and
                        min(abs(candidate-t) for t in (x,w,v)) > tol)
        if use_parabola:
            u, step_type = candidate, "parabolic"
        else:
            u = x + golden_ratio*((b-x) if x < a+(b-a)/2 else (a-x))
            step_type = "golden"
        if not (a < u < b) or abs(u-x) <= tol:
            reason = "rounding"
            break
        if not evaluator.can((u,)):
            reason = "budget"
            break
        fu = evaluator.value(u)
        previous_step = abs(u-x)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        iterations += 1
        history.append({"a": a, "b": b, "c": u, "d": None,
                        "fc": fu, "step": step_type})
    return _finish(evaluator, a, b, iterations, reason, history)
