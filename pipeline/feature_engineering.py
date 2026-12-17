import pandas as pd


def add_date_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    result = df.copy()
    parsed = pd.to_datetime(result[date_column], errors="coerce", dayfirst=True)
    result["_year"] = parsed.dt.year
    result["_month"] = parsed.dt.month
    result["_day"] = parsed.dt.day
    result["_dayofweek"] = parsed.dt.dayofweek
    return result
