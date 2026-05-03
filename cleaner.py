import pandas as pd
import numpy as np
from utils import setup_logger

logger = setup_logger()

class DataCleaner:
    def __init__(self, df, config=None):
        self.df = df.copy()
        self.original_df = df.copy()
        self.config = config or self.default_config()
        self.actions_taken = []

    def default_config(self):
        return {
            "missing_threshold": 0.4,
            "outlier_method": "iqr",
            "outlier_action": "flag",
            "date_columns": []
        }

    def profile_data(self):
        profile = {
            "rows": self.df.shape[0],
            "columns": self.df.shape[1],
            "dtypes": self.df.dtypes.astype(str).to_dict(),
            "missing_values": self.df.isnull().sum().to_dict(),
            "missing_percentage": (self.df.isnull().sum() / len(self.df) * 100).to_dict(),
            "unique_counts": self.df.nunique().to_dict(),
            "summary_stats": self.df.describe(include='all').to_dict()
        }
        return profile

    def recommend_actions(self):
        recommendations = []
        if self.df.empty:
            return ["Dataset is empty."]
            
        missing_pct = self.df.isnull().sum() / len(self.df)
        
        high_missing = missing_pct[missing_pct > self.config.get("missing_threshold", 0.4)].index.tolist()
        if high_missing:
            recommendations.append(f"Drop columns with >{self.config.get('missing_threshold', 0.4)*100:.0f}% missing values: {', '.join(high_missing)}")
            
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            recommendations.append(f"Remove {duplicates} duplicate rows.")
            
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((self.df[col] < (Q1 - 1.5 * IQR)) | (self.df[col] > (Q3 + 1.5 * IQR))).sum()
            if outliers > 0:
                recommendations.append(f"Handle {outliers} outliers in numeric column '{col}'.")
                
        return recommendations

    def log_action(self, msg):
        self.actions_taken.append(msg)
        logger.info(msg)

    def standardize_columns(self):
        self.df.columns = self.df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('[^a-z0-9_]', '', regex=True)
        self.log_action("Standardized column names to lowercase with underscores.")

    def standardize_text(self):
        for col in self.df.select_dtypes(include=['object']).columns:
            if self.df[col].dropna().empty: continue
            self.df[col] = self.df[col].astype(str).str.strip()
            self.log_action(f"Stripped whitespaces from text column '{col}'.")

    def drop_high_missing_cols(self):
        threshold = self.config.get("missing_threshold", 0.4)
        missing_pct = self.df.isnull().sum() / len(self.df)
        cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
        if cols_to_drop:
            self.df.drop(columns=cols_to_drop, inplace=True)
            self.log_action(f"Dropped columns due to >{threshold*100:.0f}% missing values: {cols_to_drop}")

    def impute_missing_values(self):
        for col in self.df.columns:
            if self.df[col].isnull().sum() == 0:
                continue
                
            if pd.api.types.is_numeric_dtype(self.df[col]):
                skewness = self.df[col].skew()
                if pd.notna(skewness) and abs(skewness) > 1:
                    val = self.df[col].median()
                    method = "median"
                else:
                    val = self.df[col].mean()
                    method = "mean"
                self.df[col] = self.df[col].fillna(val)
                self.log_action(f"Imputed missing values in '{col}' using {method} ({val:.2f}).")
            else:
                # Categorical
                mode_s = self.df[col].mode()
                if not mode_s.empty:
                    val = mode_s[0]
                    self.df[col] = self.df[col].fillna(val)
                    self.log_action(f"Imputed missing values in '{col}' using mode ('{val}').")

    def remove_duplicates(self):
        initial_len = len(self.df)
        self.df.drop_duplicates(inplace=True)
        dropped = initial_len - len(self.df)
        if dropped > 0:
            self.log_action(f"Removed {dropped} duplicate rows.")

    def convert_data_types(self):
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                sample = self.df[col].dropna().astype(str).str.strip()
                if sample.empty:
                    continue
                
                # Check for numeric strings (e.g., "1,000", "-50.5")
                is_num_regex = r'^[+-]?\d+(\.\d+)?$'
                sample_clean = sample.str.replace(',', '')
                if sample_clean.str.match(is_num_regex).mean() > 0.5:
                    self.df[col] = pd.to_numeric(self.df[col].astype(str).str.replace(',', ''), errors='coerce')
                    self.log_action(f"Converted '{col}' to numeric.")
                    continue
                
                # Check for datetimes
                date_regex = r'^\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}'
                if sample.str.match(date_regex).mean() > 0.5:
                    self.df[col] = pd.to_datetime(self.df[col], errors='coerce')
                    self.log_action(f"Converted '{col}' to datetime.")

    def handle_outliers(self):
        action = self.config.get("outlier_action", "flag")
        for col in self.df.select_dtypes(include=[np.number]).columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            if IQR == 0: continue
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers_mask = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if outlier_count > 0:
                if action == "remove":
                    self.df = self.df[~outliers_mask]
                    self.log_action(f"Removed {outlier_count} outliers from '{col}'.")
                elif action == "flag":
                    flag_col = f"{col}_is_outlier"
                    self.df[flag_col] = outliers_mask
                    self.log_action(f"Flagged {outlier_count} outliers in '{col}'.")

    def clean_data(self):
        logger.info("Starting data cleaning pipeline...")
        self.standardize_columns()
        self.convert_data_types()
        self.standardize_text()
        self.remove_duplicates()
        self.drop_high_missing_cols()
        self.impute_missing_values()
        self.handle_outliers()
        logger.info("Data cleaning pipeline completed.")
        return self.df, self.actions_taken
