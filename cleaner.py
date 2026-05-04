import pandas as pd
import numpy as np
import re
from utils import setup_logger

logger = setup_logger()

class DataCleaner:
    def __init__(self, df, config=None):
        self.df = df.copy()
        self.config = config or self.default_config()
        self.actions_taken = []

    def default_config(self):
        return {
            "missing_threshold": 0.4,
            "outlier_method": "iqr", # 'iqr' or 'zscore'
            "outlier_action": "flag", # 'flag' or 'remove'
            "date_columns": [],
            "categorical_threshold": 0.05 # ratio of unique values to total rows to consider as category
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
                
        single_val_cols = [col for col in self.df.columns if self.df[col].nunique() <= 1]
        if single_val_cols:
            recommendations.append(f"Drop irrelevant columns (single value or empty): {', '.join(single_val_cols)}")
                
        return recommendations

    def log_action(self, msg):
        self.actions_taken.append(msg)
        logger.info(msg)

    def standardize_columns(self):
        # Keep original columns mapped for later
        self.df.columns = self.df.columns.str.strip().str.lower().str.replace(' ', '_', regex=False).str.replace('[^a-z0-9_]', '', regex=True)
        self.log_action("Standardized column names to lowercase with underscores.")

    def standardize_categorical_data(self):
        for col in self.df.select_dtypes(include=['object', 'category']).columns:
            mask = self.df[col].notna()
            if not mask.any(): continue
            
            # Convert text to lowercase, remove extra spaces
            self.df.loc[mask, col] = self.df.loc[mask, col].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
            self.log_action(f"Standardized text in '{col}': lowercase and stripped extra spaces.")

    def drop_irrelevant_columns(self):
        threshold = self.config.get("missing_threshold", 0.4)
        missing_pct = self.df.isnull().sum() / len(self.df)
        cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
        
        # Also drop single value columns
        single_val_cols = [col for col in self.df.columns if self.df[col].nunique() <= 1 and col not in cols_to_drop]
        cols_to_drop.extend(single_val_cols)
        
        if cols_to_drop:
            self.df.drop(columns=cols_to_drop, inplace=True)
            self.log_action(f"Dropped irrelevant columns (high missing or single value): {cols_to_drop}")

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
            elif pd.api.types.is_datetime64_any_dtype(self.df[col]):
                mode_s = self.df[col].mode()
                if not mode_s.empty:
                    val = mode_s[0]
                    self.df[col] = self.df[col].fillna(val)
                    self.log_action(f"Imputed missing values in '{col}' using mode ('{val}').")
            else:
                # Categorical
                n_unique = self.df[col].nunique()
                total_valid = self.df[col].notna().sum()
                
                # If high cardinality (like names, IDs), fill with "Unknown"
                if total_valid > 0 and (n_unique / total_valid) > 0.5:
                    val = "unknown"
                    self.df[col] = self.df[col].fillna(val)
                    self.log_action(f"Imputed missing values in '{col}' using constant ('{val}').")
                else:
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
            self.log_action(f"Removed {dropped} duplicate rows safely.")

    def fix_data_types(self):
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                sample = self.df[col].dropna().astype(str).str.strip()
                if sample.empty:
                    continue
                
                # Check for numeric strings
                is_num_regex = r'^[+-]?\d+(\.\d+)?$'
                sample_clean = sample.str.replace(',', '', regex=False)
                if sample_clean.str.match(is_num_regex).mean() > 0.5:
                    mask = self.df[col].notna()
                    s = self.df.loc[mask, col].astype(str).str.replace(',', '', regex=False)
                    # Convert to numeric using pd.to_numeric only on valid strings and then apply
                    self.df.loc[mask, col] = pd.to_numeric(s, errors='coerce')
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                    self.log_action(f"Converted '{col}' to numeric type.")
                    continue
                
                # Check for datetimes
                date_regex = r'^\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}'
                if sample.str.match(date_regex).mean() > 0.5:
                    self.df[col] = pd.to_datetime(self.df[col], errors='coerce')
                    self.log_action(f"Converted '{col}' to datetime type.")
                    continue
                
                # Check for categorical based on cardinality
                n_unique = self.df[col].nunique()
                total_valid = self.df[col].notna().sum()
                if total_valid > 0 and (n_unique / total_valid) < self.config.get("categorical_threshold", 0.05) and n_unique < 50:
                    self.df[col] = self.df[col].astype('category')
                    self.log_action(f"Converted '{col}' to categorical type.")

    def handle_outliers(self):
        action = self.config.get("outlier_action", "flag")
        method = self.config.get("outlier_method", "iqr")
        for col in self.df.select_dtypes(include=[np.number]).columns:
            outliers_mask = pd.Series([False] * len(self.df), index=self.df.index)
            
            if method == "iqr":
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                if IQR > 0:
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    outliers_mask = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            elif method == "zscore":
                mean = self.df[col].mean()
                std = self.df[col].std()
                if std > 0:
                    z_scores = np.abs((self.df[col] - mean) / std)
                    outliers_mask = z_scores > 3
            
            outlier_count = outliers_mask.sum()
            
            if outlier_count > 0:
                if action == "remove":
                    self.df = self.df[~outliers_mask]
                    self.log_action(f"Removed {outlier_count} extreme values/outliers from '{col}' using {method.upper()}.")
                elif action == "flag":
                    flag_col = f"{col}_is_outlier"
                    self.df[flag_col] = outliers_mask
                    self.log_action(f"Flagged {outlier_count} extreme values/outliers in '{col}' using {method.upper()}.")

    def clean_formatting_issues(self):
        for col in self.df.select_dtypes(include=['object']).columns:
            mask = self.df[col].notna()
            if not mask.any(): continue
            
            s = self.df.loc[mask, col].astype(str)
            
            # Format emails if present
            email_mask = s.str.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', na=False)
            if email_mask.any():
                self.df.loc[s[email_mask].index, col] = s[email_mask].str.lower().str.strip()
                self.log_action(f"Formatted email addresses in '{col}'.")
            
            # Format phone numbers (basic cleanup of non-digits if it looks like a phone)
            phone_mask = s.str.match(r'^\+?[\d\s\-\(\)]+$', na=False)
            if phone_mask.mean() > 0.3:  # if > 30% looks like phone number pattern
                self.df.loc[s[phone_mask].index, col] = s[phone_mask].str.replace(r'[^\d\+]', '', regex=True)
                self.log_action(f"Cleaned phone number formats in '{col}'.")
                
            # Remove special characters from general text (excluding punctuation commonly used)
            if email_mask.mean() <= 0.3 and phone_mask.mean() <= 0.3:
                self.df.loc[mask, col] = s.str.replace(r'[^\w\s\.,;!?-]', '', regex=True)
                self.log_action(f"Removed special characters from '{col}'.")

    def validate_business_rules(self):
        # Example validation: numeric values like age or price shouldn't be negative
        for col in self.df.select_dtypes(include=[np.number]).columns:
            if any(keyword in col.lower() for keyword in ['age', 'price', 'amount', 'salary', 'quantity']):
                negatives = self.df[self.df[col] < 0]
                if not negatives.empty:
                    self.df.loc[self.df[col] < 0, f"{col}_is_invalid"] = True
                    self.log_action(f"Flagged {len(negatives)} negative values in '{col}' as invalid business rule.")
        
        # Example validation: dates shouldn't be in the future (optional rule, but good for certain datasets)
        for col in self.df.select_dtypes(include=['datetime64']).columns:
            # Need to handle timezone-aware or naive datetimes carefully
            try:
                now = pd.Timestamp.now()
                if self.df[col].dt.tz is not None:
                    now = now.tz_localize(self.df[col].dt.tz)
                future_dates = self.df[self.df[col] > now]
                if not future_dates.empty:
                    self.df.loc[self.df[col] > now, f"{col}_is_future"] = True
                    self.log_action(f"Flagged {len(future_dates)} future dates in '{col}' as inconsistent.")
            except Exception as e:
                pass

    def optimize_memory(self):
        start_mem = self.df.memory_usage(deep=True).sum() / 1024**2
        
        for col in self.df.select_dtypes(include=['int', 'float']).columns:
            self.df[col] = pd.to_numeric(self.df[col], downcast='integer')
            if self.df[col].dtype == 'float64':
                self.df[col] = pd.to_numeric(self.df[col], downcast='float')
        
        end_mem = self.df.memory_usage(deep=True).sum() / 1024**2
        if start_mem > 0:
            reduction = 100 * (start_mem - end_mem) / start_mem
            self.log_action(f"Optimized memory: {start_mem:.2f}MB to {end_mem:.2f}MB ({reduction:.1f}% reduction).")

    def clean_data(self):
        logger.info("Starting data cleaning pipeline...")
        self.optimize_memory()
        self.standardize_columns()
        self.fix_data_types()
        self.standardize_categorical_data()
        self.clean_formatting_issues()
        self.remove_duplicates()
        self.drop_irrelevant_columns()
        self.impute_missing_values()
        self.handle_outliers()
        self.validate_business_rules()
        self.optimize_memory() # Final pass after all transforms
        logger.info("Data cleaning pipeline completed.")
        return self.df, self.actions_taken
