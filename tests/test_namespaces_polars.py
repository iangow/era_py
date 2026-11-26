import polars as pl
import pytest

import era_pl


def test_ntile_excludes_nulls_from_bucket_sizes():
    df = pl.DataFrame({"x": [1.0, 2.0, None, 3.0, 4.0]})

    out = df.select(pl.col("x").era.ntile(2).alias("tile"))

    assert out["tile"].to_list() == [1, 1, None, 2, 2]
    assert out.schema["tile"] == pl.Int32


def test_ntile_excludes_nulls_within_groups():
    df = pl.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "x": [1.0, None, 2.0, 1.0, 2.0, 3.0],
        }
    )

    out = df.with_columns(pl.col("x").era.ntile(2).over("g").alias("tile"))

    assert out["tile"].to_list() == [1, None, 2, 1, 1, 2]


def test_ntile_puts_larger_buckets_first():
    df = pl.DataFrame({"x": range(6)})

    out = df.select(pl.col("x").era.ntile(4).alias("tile"))

    assert out["tile"].to_list() == [1, 1, 2, 2, 3, 4]


def test_ntile_does_not_skip_buckets_when_n_exceeds_observations():
    df = pl.DataFrame({"x": [1.0, None, 2.0]})

    out = df.select(pl.col("x").era.ntile(4).alias("tile"))

    assert out["tile"].to_list() == [1, None, 2]


def test_ntile_requires_positive_bucket_count():
    with pytest.raises(ValueError, match="positive integer"):
        pl.col("x").era.ntile(0)


def test_winsorize_linear_within_groups():
    df = pl.DataFrame(
        {
            "group": ["a"] * 4 + ["b"] * 4 + ["c"],
            "x": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, None],
        }
    )

    result = df.lazy().with_columns(
        pl.col("x").era.winsorize(0.25, quantile_method="linear").over("group")
    ).collect()

    assert result["x"].to_list() == [1.75, 2.0, 3.0, 3.25, 17.5, 20.0, 30.0, 32.5, None]


def test_truncate_linear_with_one_sided_tail():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, None]})

    result = df.select(
        pl.col("x").era.truncate(prob=None, p_low=0.005, quantile_method="linear")
    )

    assert result["x"].to_list() == [None, 2.0, 3.0, 4.0, None]


@pytest.mark.parametrize("method", ["winsorize", "truncate"])
def test_tail_helpers_reject_unknown_quantile_method(method):
    with pytest.raises(ValueError, match="quantile_method"):
        getattr(pl.col("x").era, method)(quantile_method="unknown")


def test_winsorize_matches_r_type_2_on_discontinuities():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.winsorize(0.25).alias("x"))

    assert out["x"].to_list() == [1.5, 2.0, 3.0, 3.5]


def test_winsorize_matches_r_type_2_between_discontinuities():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.winsorize(0.30).alias("x"))

    assert out["x"].to_list() == [2.0, 2.0, 3.0, 3.0]


def test_winsorize_respects_grouped_counts_for_type_2():
    df = pl.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "x": [1.0, 2.0, 100.0, 1.0, 2.0, 100.0],
        }
    )

    out = df.with_columns(pl.col("x").era.winsorize(1 / 3).over("g").alias("w"))

    assert out["w"].to_list() == [1.5, 2.0, 51.0, 1.5, 2.0, 51.0]


def test_winsorize_matches_r_type_2_with_ties():
    df = pl.DataFrame({"x": [1.0, 2.0, 2.0, 3.0, 4.0, 100.0]})

    out_025 = df.select(pl.col("x").era.winsorize(0.25).alias("x"))
    out_0333 = df.select(pl.col("x").era.winsorize(1 / 3).alias("x"))

    assert out_025["x"].to_list() == [2.0, 2.0, 2.0, 3.0, 4.0, 4.0]
    assert out_0333["x"].to_list() == [2.0, 2.0, 2.0, 3.0, 3.5, 3.5]


def test_winsorize_allows_one_sided_tail_override():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.winsorize(prob=0.25, p_high=0.50).alias("x"))

    assert out["x"].to_list() == [1.5, 2.0, 2.5, 2.5]


def test_winsorize_uses_explicit_tails_when_both_are_supplied():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.winsorize(prob=0.01, p_low=0.25, p_high=0.75).alias("x"))

    assert out["x"].to_list() == [1.5, 2.0, 3.0, 3.5]


def test_winsorize_supports_one_sided_when_prob_is_none():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.winsorize(prob=None, p_high=0.50).alias("x"))

    assert out["x"].to_list() == [1.0, 2.0, 2.5, 2.5]


def test_winsorize_prob_is_equivalent_to_explicit_symmetric_tails():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})

    out_prob = df.select(pl.col("x").era.winsorize(prob=0.01).alias("x"))
    out_explicit = df.select(
        pl.col("x").era.winsorize(p_low=0.01, p_high=0.99).alias("x")
    )

    assert out_prob["x"].to_list() == out_explicit["x"].to_list()


def test_truncate_supports_one_sided_tail_override():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.truncate(prob=0.25, p_high=0.50).alias("x"))

    assert out["x"].to_list() == [None, 2.0, None, None]


def test_truncate_supports_one_sided_when_prob_is_none():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    out = df.select(pl.col("x").era.truncate(prob=None, p_low=0.25).alias("x"))

    assert out["x"].to_list() == [None, 2.0, 3.0, 4.0]


def test_truncate_prob_is_equivalent_to_explicit_symmetric_tails():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})

    out_prob = df.select(pl.col("x").era.truncate(prob=0.01).alias("x"))
    out_explicit = df.select(
        pl.col("x").era.truncate(p_low=0.01, p_high=0.99).alias("x")
    )

    assert out_prob["x"].to_list() == out_explicit["x"].to_list()


def test_winsorize_requires_at_least_one_cutoff():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

    with pytest.raises(ValueError, match="At least one"):
        df.select(pl.col("x").era.winsorize(prob=None).alias("x"))


def test_winsorize_returns_null_for_all_null_group_in_over():
    # A group where every value is null should yield nulls, not ComputeError.
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b"],
            "x": [None, None, 1.0],
        },
        schema={"g": pl.String, "x": pl.Float64},
    )

    out = df.with_columns(pl.col("x").era.winsorize().over("g").alias("w"))

    assert out["w"].to_list() == [None, None, 1.0]


def test_truncate_returns_null_for_all_null_group_in_over():
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b"],
            "x": [None, None, 1.0],
        },
        schema={"g": pl.String, "x": pl.Float64},
    )

    out = df.with_columns(pl.col("x").era.truncate().over("g").alias("w"))

    assert out["w"].to_list() == [None, None, 1.0]


@pytest.mark.parametrize("engine", ["auto", "streaming", "in-memory"])
def test_lazy_grouped_tail_helpers_match_reference_values(engine):
    # Lazy queries use the streaming engine by default in Polars 2.
    # Unequal group sizes and all-null groups exercise the type-2 cutoffs.
    df = pl.DataFrame({
        "g": ["a", "b", "a", "b", "a", "b", "b", "c", "c"],
        "x": [1.0, 1.0, 2.0, 2.0, 100.0, 3.0, 4.0, None, None],
    })
    out = (
        df.lazy()
        .with_columns(
            w=pl.col("x").era.winsorize(1 / 3).over("g"),
            t=pl.col("x").era.truncate(1 / 3).over("g"),
        )
        .collect(engine=engine)
    )

    assert out["w"].to_list() == [1.5, 2.0, 2.0, 2.0, 51.0, 3.0, 3.0, None, None]
    assert out["t"].to_list() == [None, None, 2.0, 2.0, None, 3.0, None, None, None]
