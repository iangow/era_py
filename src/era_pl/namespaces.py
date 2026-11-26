from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal

import polars as pl


def _quantile_type2(expr: pl.Expr, prob: float) -> pl.Expr:
    """Return an expression matching R's ``quantile(type = 2)`` rule.

    This is the quantile definition used by ``farr::winsorize()``:
    use the next order statistic when ``n * p`` is non-integer and
    average adjacent order statistics when ``n * p`` is exactly integer.
    """

    sorted_expr = expr.drop_nulls().sort()
    n = expr.count()
    n_f = n.cast(pl.Float64)
    max_idx = (n - 1).clip(lower_bound=0)
    np = n_f * pl.lit(prob)
    floor_np = np.floor()
    is_integer = (np - floor_np).abs() < 1e-12
    use_midpoint = (pl.lit(0.0) < np) & (np < n_f) & is_integer

    # When n * p is not integer, type = 2 uses the next order statistic.
    upper_idx = (
        pl.when(np <= 1)
        .then(pl.lit(0))
        .when(np >= n_f)
        .then(max_idx)
        .otherwise(np.ceil().cast(pl.Int64) - 1)
        .cast(pl.UInt32)
    )
    lower_mid_idx = (
        (floor_np.cast(pl.Int64) - 1)
        .clip(lower_bound=0, upper_bound=max_idx)
        .cast(pl.UInt32)
    )
    upper_mid_idx = (
        floor_np.cast(pl.Int64)
        .clip(lower_bound=0, upper_bound=max_idx)
        .cast(pl.UInt32)
    )

    # At discontinuities (integer n * p), type = 2 averages adjacent values.
    # Use .slice(idx, 1).first() instead of .get(idx) so that groups where
    # all values are null (making sorted_expr empty) return null rather than
    # raising a ComputeError.
    midpoint = (
        sorted_expr.slice(lower_mid_idx, 1).first()
        + sorted_expr.slice(upper_mid_idx, 1).first()
    ) / 2
    return pl.when(use_midpoint).then(midpoint).otherwise(
        sorted_expr.slice(upper_idx, 1).first()
    )


def _tail_cutoffs(
    expr: pl.Expr,
    prob: float | None,
    p_low: float | None,
    p_high: float | None,
    quantile_method: Literal["type2", "linear"],
) -> tuple[pl.Expr | None, pl.Expr | None]:
    """Build the requested tail cutoffs, honoring explicit probabilities."""
    if p_low is None and prob is not None:
        p_low = prob
    if p_high is None and prob is not None:
        p_high = 1 - prob

    if p_low is None and p_high is None:
        raise ValueError(
            "At least one of `prob`, `p_low`, or `p_high` must be supplied."
        )

    if quantile_method == "type2":
        quantile = partial(_quantile_type2, expr)
    elif quantile_method == "linear":
        quantile = partial(expr.quantile, interpolation="linear")
    else:
        raise ValueError("quantile_method must be 'type2' or 'linear'.")

    lower = quantile(p_low) if p_low is not None else None
    upper = quantile(p_high) if p_high is not None else None
    return lower, upper


@pl.api.register_expr_namespace("era")
class EraExpr:
    """Custom expression helpers used throughout the Polars-facing API."""

    def __init__(self, expr: pl.Expr):
        self._expr = expr

    def ntile(self, n: int) -> pl.Expr:
        """Assign observations to ``n`` approximately equal-sized buckets.

        This mirrors the common SQL/R ``ntile`` idea and is typically used with
        ``.over(...)`` to create within-group deciles, quintiles, and similar
        ranked portfolios. Null values remain null and are excluded when bucket
        sizes are calculated.
        """

        if n < 1:
            raise ValueError("n must be a positive integer")

        rank = self._expr.rank("ordinal").cast(pl.Int64) - 1
        count = self._expr.count().cast(pl.Int64)
        small_bucket_size = count // n
        large_bucket_size = small_bucket_size + 1
        num_large_buckets = count % n
        large_bucket_observations = large_bucket_size * num_large_buckets
        return (
            pl.when(rank < large_bucket_observations)
            .then(rank // large_bucket_size + 1)
            .otherwise(
                (rank - large_bucket_observations)
                // small_bucket_size.clip(lower_bound=1)
                + num_large_buckets
                + 1
            )
            .cast(pl.Int32)
            .name.keep()
        )

    def winsorize(
        self,
        prob: float | None = 0.01,
        p_low: float | None = None,
        p_high: float | None = None,
        *,
        quantile_method: Literal["type2", "linear"] = "type2",
    ) -> pl.Expr:
        """Clip values to the requested quantile cutoffs.

        The default `quantile_method="type2"` follows `farr::winsorize()`.
        Use `quantile_method="linear"` for Polars' linear interpolation.

        - `winsorize(prob=0.01)` is equivalent to
          `winsorize(p_low=0.01, p_high=0.99)`.
        - Explicit `p_low` and `p_high` override the corresponding defaults
          implied by `prob`.
        - With `prob=None`, only the explicitly supplied sides are applied.
        """
        lower, upper = _tail_cutoffs(self._expr, prob, p_low, p_high, quantile_method)
        out = self._expr
        if lower is not None:
            out = out.clip(lower_bound=lower)
        if upper is not None:
            out = out.clip(upper_bound=upper)
        return out.name.keep()

    def truncate(
        self,
        prob: float | None = 0.01,
        p_low: float | None = None,
        p_high: float | None = None,
        *,
        quantile_method: Literal["type2", "linear"] = "type2",
    ) -> pl.Expr:
        """Set values outside the requested quantile cutoffs to null.

        Argument resolution and quantile methods match :meth:`winsorize`.
        """
        lower, upper = _tail_cutoffs(self._expr, prob, p_low, p_high, quantile_method)
        keep = pl.lit(True)
        if lower is not None:
            keep = keep & (self._expr >= lower)
        if upper is not None:
            keep = keep & (self._expr <= upper)
        return pl.when(keep).then(self._expr).otherwise(None).name.keep()

    def div_if_pos(self, other: str | pl.Expr) -> pl.Expr:
        """Divide by ``other`` only when the denominator is strictly positive.

        The result is null when the denominator is zero, negative, or null.
        This is convenient for ratio construction in accounting-style pipelines
        where non-positive denominators are usually treated as invalid.
        """

        denom = pl.col(other) if isinstance(other, str) else other
        return (
            pl.when(denom > 0)
            .then(self._expr / denom)
            .otherwise(None)
        ).name.keep()


def _with_group_keys(
    fun: Callable[[pl.DataFrame], pl.DataFrame],
    by: list[str],
):
    def wrapped(g: pl.DataFrame) -> pl.DataFrame:
        keys = g.select(by).row(0, named=True)
        res = fun(g)
        if not isinstance(res, pl.DataFrame):
            raise TypeError("fun(g) must return a Polars DataFrame")
        if res.height != 1:
            raise ValueError(
                "fun(g) must return exactly one row per group"
            )
        return pl.DataFrame({k: [keys[k]] for k in by}).hstack(res)

    return wrapped


@pl.api.register_dataframe_namespace("era")
class EraDataFrame:
    """Custom DataFrame helpers used throughout the Polars-facing API."""

    def __init__(self, df: pl.DataFrame):
        self._df = df

    def map_by(self, by: list[str], fun):
        """Apply ``fun`` to each group and preserve the grouping keys.

        ``fun`` must accept a Polars DataFrame for one group and return a
        one-row Polars DataFrame. The grouping columns listed in ``by`` are
        reattached automatically to the returned result.
        """

        return self._df.group_by(*by).map_groups(_with_group_keys(fun, by))
