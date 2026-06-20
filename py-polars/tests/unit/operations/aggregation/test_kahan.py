"""Opt-in Kahan/Neumaier compensated summation for sum() and mean()."""

import polars as pl

# Ill-conditioned input: the true sum is 3.0, but 1e16 + 1 rounds back to 1e16,
# so a naive accumulation drifts to 2.0. Compensated summation recovers 3.0.
ILL = [1e16, 1.0, -1e16, 1.0, 1.0]


def test_series_sum_use_kahan() -> None:
    s = pl.Series("a", ILL)
    # Default (and explicit False) keep the existing, drifting behavior.
    assert s.sum() == 2.0
    assert s.sum(use_kahan=False) == 2.0
    # Opting in recovers the exact total.
    assert s.sum(use_kahan=True) == 3.0


def test_series_mean_use_kahan() -> None:
    s = pl.Series("a", ILL)
    assert s.mean() == 2.0 / 5.0
    assert s.mean(use_kahan=True) == 3.0 / 5.0


def test_expr_sum_use_kahan() -> None:
    df = pl.DataFrame({"a": ILL})
    assert df.select(pl.col("a").sum()).item() == 2.0
    assert df.select(pl.col("a").sum(use_kahan=True)).item() == 3.0
    assert df.select(pl.col("a").mean(use_kahan=True)).item() == 3.0 / 5.0


def test_sum_use_kahan_noop_on_integers() -> None:
    # use_kahan is a no-op for integer dtypes (exact under addition).
    assert pl.Series("a", [1, 2, 3]).sum(use_kahan=True) == 6


def test_grouped_sum_unaffected_by_use_kahan() -> None:
    # Grouped aggregation already uses compensated summation, so the flag must
    # not change grouped results (it neither upgrades nor downgrades them).
    df = pl.DataFrame({"g": [0, 0, 0, 0, 0], "a": ILL})
    base = df.group_by("g").agg(pl.col("a").sum()).get_column("a").item()
    flagged = df.group_by("g").agg(pl.col("a").sum(use_kahan=True)).get_column("a").item()
    assert base == flagged
