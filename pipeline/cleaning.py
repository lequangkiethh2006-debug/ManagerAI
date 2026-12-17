import pandas as pd
import numpy as np


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].replace(r"^\s*$", np.nan, regex=True)
    for column in cleaned.select_dtypes(include=["number"]).columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna("Unknown")
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    return cleaned
