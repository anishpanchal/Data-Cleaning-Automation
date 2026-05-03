import logging
import json
import os
import pandas as pd
from datetime import datetime
from tempfile import gettempdir

def setup_logger(log_dir="output"):
    # In serverless runtimes (like Vercel), project directories are read-only.
    # Try requested log_dir first, then fall back to writable temp storage.
    chosen_log_dir = log_dir
    try:
        os.makedirs(chosen_log_dir, exist_ok=True)
    except OSError:
        chosen_log_dir = os.path.join(gettempdir(), "data_cleaning_logs")
        os.makedirs(chosen_log_dir, exist_ok=True)
    
    log_file = os.path.join(chosen_log_dir, f"cleaning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    # Remove all handlers associated with the root logger object to avoid duplicate logs in Streamlit
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
        
    handlers = [logging.StreamHandler()]
    try:
        handlers.insert(0, logging.FileHandler(log_file))
    except OSError:
        # If file logging is not possible, keep stdout logging only.
        pass
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    return logging.getLogger("DataCleaner")

def load_config(config_path):
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        return {}

def calculate_quality_score(df, initial_rows, initial_cols):
    if df.empty:
        return 0
    
    score = 100
    
    # Penalty for missing values
    missing_ratio = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
    score -= (missing_ratio * 50)  # Max 50 points penalty
    
    # Penalty for duplicated rows
    duplicate_ratio = df.duplicated().sum() / df.shape[0]
    score -= (duplicate_ratio * 30) # Max 30 points penalty
    
    # Penalty for completely empty columns
    empty_cols = df.isnull().all().sum()
    score -= (empty_cols * 10)
    
    return max(0, round(score, 2))

def generate_html_report(before_profile, after_profile, actions, output_path):
    html_content = f"""
    <html>
    <head>
        <title>Data Cleaning Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; color: #333; }}
            h1, h2 {{ color: #2c3e50; }}
            .section {{ margin-bottom: 20px; }}
            .metrics {{ display: flex; gap: 20px; }}
            .metric-box {{ border: 1px solid #ddd; padding: 15px; border-radius: 8px; background-color: #f9f9f9; width: 300px; }}
            ul {{ line-height: 1.6; }}
            li {{ margin-bottom: 5px; }}
        </style>
    </head>
    <body>
        <h1>Data Cleaning Report</h1>
        
        <div class="section">
            <h2>Actions Taken</h2>
            <ul>
                {"".join(f"<li>{action}</li>" for action in actions)}
            </ul>
        </div>
        
        <div class="section metrics">
            <div class="metric-box">
                <h3>Before Cleaning</h3>
                <p><strong>Rows:</strong> {before_profile['rows']}</p>
                <p><strong>Columns:</strong> {before_profile['columns']}</p>
                <p><strong>Missing Values:</strong> {sum(before_profile['missing_values'].values())}</p>
            </div>
            <div class="metric-box">
                <h3>After Cleaning</h3>
                <p><strong>Rows:</strong> {after_profile['rows']}</p>
                <p><strong>Columns:</strong> {after_profile['columns']}</p>
                <p><strong>Missing Values:</strong> {sum(after_profile['missing_values'].values())}</p>
            </div>
        </div>
    </body>
    </html>
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    return output_path
