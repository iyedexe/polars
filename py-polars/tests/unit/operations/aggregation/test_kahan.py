"""Opt-in Kahan/Neumaier compensated summation for cum_sum."""

import polars as pl

# Ill-conditioned input: the true sum is 3.0, but 1e16 + 1.0 rounds straight
# back to 1e16, so naive f64 accumulation drifts to 2.0. The compensated
# (Neumaier / Kahan-Babuska) path recovers the exact total.
ILL = [1e16, 1.0, -1e16, 1.0, 1.0]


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
