import pandas as pd
import numpy as np
from cleaner import DataCleaner
import pytest

@pytest.fixture
def sample_df():
    data = {
        "First Name ": ["John ", "Jane", "Bob", "Alice", "John "],
        "Age": [28, np.nan, 45, 32, 28],
        "Salary": ["50,000", "60000", "75000", "65,000", "50,000"],
        "Join_Date": ["2021-01-15", "2020-05-20", np.nan, "2019-11-01", "2021-01-15"],
        "Department": ["IT", "HR", "Finance", "IT", "IT"],
        "Bonus": [np.nan, 5000, np.nan, 1000, np.nan], # High missing
        "Outlier_Col": [10, 12, 15, 1000, 10]
    }
    return pd.DataFrame(data)

def test_standardize_columns(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.standardize_columns()
    expected_cols = ["first_name", "age", "salary", "join_date", "department", "bonus", "outlier_col"]
    assert list(cleaner.df.columns) == expected_cols

def test_standardize_categorical_data(sample_df):
    cleaner = DataCleaner(sample_df)
    # The First Name column has spaces inside strings
    cleaner.standardize_categorical_data()
    assert cleaner.df["First Name "].iloc[0] == "john"

def test_remove_duplicates(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.remove_duplicates()
    assert len(cleaner.df) == 4

def test_drop_irrelevant_columns(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.drop_irrelevant_columns()
    # Bonus column has 3/5 missing -> 60%, threshold is 40%
    assert "Bonus" not in cleaner.df.columns

def test_fix_data_types(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.fix_data_types()
    assert pd.api.types.is_numeric_dtype(cleaner.df["Salary"])
    assert pd.api.types.is_datetime64_any_dtype(cleaner.df["Join_Date"])

def test_impute_missing_values(sample_df):
    cleaner = DataCleaner(sample_df)
    cleaner.fix_data_types()
    cleaner.impute_missing_values()
    assert cleaner.df["Age"].isnull().sum() == 0

def test_full_pipeline(sample_df):
    cleaner = DataCleaner(sample_df)
    df_clean, actions = cleaner.clean_data()
    
    assert len(df_clean) == 4
    assert "bonus" not in df_clean.columns
    assert pd.api.types.is_numeric_dtype(df_clean["salary"])
    assert df_clean["age"].isnull().sum() == 0
