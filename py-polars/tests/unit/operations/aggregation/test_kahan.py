"""Opt-in Kahan/Neumaier compensated summation for sum, mean and cum_sum."""

import polars as pl

# Ill-conditioned input: the true sum is 3.0, but 1e16 + 1.0 rounds straight
# back to 1e16, so naive f64 accumulation drifts to 2.0. The compensated
# (Neumaier / Kahan-Babuska) path recovers the exact total.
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


def test_lazy_use_kahan_streaming() -> None:
    # The streaming engine reduces over worker partials whose combine order is
    # not deterministic, so exact recovery on ill-conditioned input cannot be
    # asserted here (the eager tests cover precision). Compensation applies
    # within each partial; this guards that the flag threads through the
    # streaming lowering and stays exact on well-conditioned data.
    lf = pl.LazyFrame({"a": [float(i) for i in range(1_000)]})
    out = lf.select(
        pl.col("a").sum(use_kahan=True).alias("sum"),
        pl.col("a").mean(use_kahan=True).alias("mean"),
    ).collect(engine="streaming")
    assert out["sum"].item() == 499_500.0
    assert out["mean"].item() == 499.5


def test_sum_use_kahan_noop_on_integers() -> None:
    # use_kahan is a no-op for integer dtypes (exact under addition).
    assert pl.Series("a", [1, 2, 3]).sum(use_kahan=True) == 6


def test_grouped_sum_unaffected_by_use_kahan() -> None:
    # Grouped aggregation already uses compensated summation, so the flag must
    # not change grouped results (it neither upgrades nor downgrades them).
    df = pl.DataFrame({"g": [0, 0, 0, 0, 0], "a": ILL})
    base = df.group_by("g").agg(pl.col("a").sum()).get_column("a").item()
    flagged = (
        df.group_by("g").agg(pl.col("a").sum(use_kahan=True)).get_column("a").item()
    )
    assert base == flagged


def test_cum_sum_kahan_recovers_precision() -> None:
    s = pl.Series("a", ILL)

    # The default is unchanged and still drifts.
    assert s.cum_sum().to_list()[-1] == 2.0
    assert s.cum_sum(use_kahan=False).to_list()[-1] == 2.0

    # Opting in recovers the exact answer.
    assert s.cum_sum(use_kahan=True).to_list()[-1] == 3.0


def test_cum_sum_kahan_default_matches_explicit_false() -> None:
    s = pl.Series("a", [1.0, 2.0, 3.0, 4.0])
    assert s.cum_sum().to_list() == s.cum_sum(use_kahan=False).to_list()
    assert s.cum_sum(use_kahan=True).to_list() == [1.0, 3.0, 6.0, 10.0]


def test_cum_sum_kahan_noop_on_integers() -> None:
    # use_kahan is a silent no-op for integer dtypes (exact under addition).
    s = pl.Series("a", [1, 2, 3])
    assert s.cum_sum(use_kahan=True).to_list() == [1, 3, 6]


def test_cum_sum_kahan_expr_and_reverse() -> None:
    df = pl.DataFrame({"a": ILL})
    out = df.select(
        pl.col("a").cum_sum(use_kahan=True).alias("fwd"),
        pl.col("a").cum_sum(reverse=True, use_kahan=True).alias("rev"),
    )
    # Forward total at the end and reverse total at the start are both exact.
    assert out["fwd"].to_list()[-1] == 3.0
    assert out["rev"].to_list()[0] == 3.0
