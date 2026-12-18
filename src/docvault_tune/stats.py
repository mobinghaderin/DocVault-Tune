"""Statistics for comparing eval runs.

An eval score is a sample mean over a few dozen cases, so "62% vs 58%" is often noise.
Ported from DocVault Evals. Every comparison here is paired (both models answer the same
cases) and reports an interval or a p-value:

* `wilson_interval`: confidence interval for a pass rate. Unlike the normal approximation,
  it behaves at 0%, 100% and small n.
* `bootstrap_ci`: percentile bootstrap for the mean of any per-case metric.
* `paired_bootstrap`: CI and two-sided p-value for the mean difference of two systems on
  the same cases. Resampling cases (not scores) keeps the pairing.
* `mcnemar`: exact test for paired pass/fail outcomes. Only the discordant cases (one
  passes, the other fails) carry information; agreements cancel.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def wilson_interval(passes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = passes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


@dataclass(slots=True)
class PairedResult:
    mean_a: float
    mean_b: float
    diff: float  # b - a
    ci_low: float
    ci_high: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedResult:
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    d = xb - xa
    n = d.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = d[idx].mean(axis=1)
    # Two-sided p: how often a resample centred on zero is as extreme as the observed mean.
    centred = boot - d.mean()
    p = float((np.abs(centred) >= abs(d.mean())).mean()) if n else 1.0
    return PairedResult(
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        diff=float(d.mean()),
        ci_low=float(np.quantile(boot, alpha / 2)),
        ci_high=float(np.quantile(boot, 1 - alpha / 2)),
        p_value=max(p, 1 / n_resamples),
        n=n,
    )


@dataclass(slots=True)
class McNemarResult:
    a_only: int  # cases A passes and B fails
    b_only: int  # cases B passes and A fails
    p_value: float

    @property
    def discordant(self) -> int:
        return self.a_only + self.b_only


def mcnemar(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> McNemarResult:
    """Exact (binomial) McNemar test, two-sided."""
    if len(a_pass) != len(b_pass):
        raise ValueError("paired samples must have the same length")
    a_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        return McNemarResult(0, 0, 1.0)
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemarResult(a_only, b_only, min(1.0, 2 * tail))
