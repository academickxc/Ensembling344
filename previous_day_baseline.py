import pandas as pd


def previous_day_predictions(target, timestamps):
    """Look up demand at the same hour on the previous day."""
    times = pd.DatetimeIndex(timestamps.loc[target.index])
    actual_by_hour = pd.Series(target.to_numpy(), index=times)
    yesterday = actual_by_hour.reindex(times - pd.Timedelta(days=1))
    return pd.Series(yesterday.to_numpy(), index=target.index)
