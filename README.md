# Smart Data Cleaning Assistant

A production-style Python project built with Pandas, NumPy, and Streamlit to automatically clean and profile datasets.

## Features

- **Automated Cleaning Pipeline**: 
  - Standardizes column names.
  - Drops columns with > 40% missing values.
  - Imputes missing numerical and categorical values.
  - Removes duplicate rows.
  - Converts data types (e.g., date strings, numeric strings with commas).
  - Detects and flags/removes outliers using the IQR method.
- **Data Profiling**: Generates insights like missing value percentages, unique counts, and summary statistics.
- **Intelligent Recommendations**: Suggests actions before running the pipeline.
- **Reporting**: Generates an HTML report showing before/after results.
- **Interactive UI**: A Streamlit interface to upload files (CSV/Excel), view recommendations, and download the cleaned results.
- **Logging**: All actions are logged to the `output/` directory.

## Installation

1. Clone or download this repository.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run main.py
   ```
2. Upload a CSV or Excel file (you can use the included `sample_dataset.csv`).
3. View the generated profile and recommendations.
4. Configure the threshold settings in the sidebar.
5. Click **Start Cleaning Pipeline**.
6. Download the cleaned data and HTML report.

## Project Structure

- `main.py`: Streamlit application and entry point.
- `cleaner.py`: Contains the `DataCleaner` class with the core cleaning logic.
- `utils.py`: Helper functions for logging, configuration, and report generation.
- `config.json`: Default cleaning configuration.
- `sample_dataset.csv`: A sample dataset to test the assistant.
- `requirements.txt`: Project dependencies.
- `output/`: Directory where logs and reports are saved.
