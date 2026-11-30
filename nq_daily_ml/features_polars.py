"""Polars daily feature operations for the v1.9 research notebook."""
import polars as pl


def read_daily_snapshot(path):
    return pl.read_csv(path, try_parse_dates=True, schema_overrides={"volume": pl.Float64})


def daily_features(close, move, high_low, multiplier, delay=0):
    """Return features on the input calendar. Nulls represent unavailable observations."""
    frame = pl.DataFrame({"close": close, "move": move, "range_dollars": high_low},
                         nan_to_null=True)
    move = pl.col("move")
    px = pl.col("close")
    rng = pl.col("range_dollars")
    return (frame.lazy()
            .with_columns(vol=move.rolling_std(20, min_samples=15).clip(lower_bound=25))
            .select(
                abs_recent=(move.abs() / pl.col("vol")).shift(delay),
                range=(rng / pl.col("vol")).shift(delay),
                vol_ratio=(move.rolling_std(5) / pl.col("vol")).shift(delay),
                **{f"mom{n}": (px.diff(n) * multiplier / (pl.col("vol") * n**0.5)).shift(delay)
                   for n in (21, 63, 252)},
                rel_range=(rng.rolling_mean(10, min_samples=8) / pl.col("vol")).shift(delay),
                vol=pl.col("vol").shift(delay),
                EWMA=(move.abs().ewm_mean(span=20, adjust=True, min_samples=15,
                                          ignore_nulls=False).forward_fill().shift(delay)),
            ).collect())
