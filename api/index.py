import json
from io import BytesIO

from flask import Flask, jsonify, request

app = Flask(__name__)


@app.get("/")
def root():
    return jsonify(
        {
            "message": "Smart Data Cleaning Assistant API is running on Vercel.",
            "usage": "POST a CSV/XLSX file to /clean as multipart form-data with key 'file'.",
        }
    )


@app.post("/clean")
def clean():
    # Lazy imports reduce cold-start failures in serverless environments.
    # If dependencies fail, we return a structured error instead of crashing invocation.
    try:
        import pandas as pd
        from cleaner import DataCleaner
        from utils import calculate_quality_score
    except Exception as exc:
        return jsonify({"error": f"Server import failed: {exc}"}), 500

    uploaded = request.files.get("file")
    if uploaded is None:
        return jsonify({"error": "Missing file upload. Use form-data key 'file'."}), 400

    filename = (uploaded.filename or "").lower()
    config_raw = request.form.get("config")
    config = {}
    if config_raw:
        try:
            config = json.loads(config_raw)
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid JSON in 'config' form field."}), 400

    try:
        file_bytes = BytesIO(uploaded.read())
        if filename.endswith(".csv"):
            df = pd.read_csv(file_bytes)
        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(file_bytes)
        else:
            return jsonify({"error": "Unsupported file type. Upload .csv, .xlsx, or .xls"}), 400

        cleaner = DataCleaner(df, config=config)
        before_profile = cleaner.profile_data()
        cleaned_df, actions = cleaner.clean_data()
        after_profile = cleaner.profile_data()

        initial_score = calculate_quality_score(df, df.shape[0], df.shape[1])
        final_score = calculate_quality_score(cleaned_df, df.shape[0], df.shape[1])

        return jsonify(
            {
                "rows_before": before_profile["rows"],
                "rows_after": after_profile["rows"],
                "columns_before": before_profile["columns"],
                "columns_after": after_profile["columns"],
                "quality_score_before": initial_score,
                "quality_score_after": final_score,
                "actions": actions,
                "cleaned_preview": cleaned_df.head(20).fillna("").to_dict(orient="records"),
            }
        )
    except Exception as exc:  # pragma: no cover
        return jsonify({"error": str(exc)}), 500
