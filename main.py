import streamlit as st
import pandas as pd
import json
import os
from cleaner import DataCleaner
from utils import calculate_quality_score, generate_html_report, load_config
import base64

st.set_page_config(page_title="Smart Data Cleaning Assistant", page_icon="🧹", layout="wide")

def inject_custom_css():
    st.markdown("""
    <style>
    /* Smooth fade-in for the main app container */
    .block-container {
        animation: fadeIn 0.8s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Smooth button hover effects */
    .stButton>button {
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    .stButton>button:hover {
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 6px 12px rgba(0,0,0,0.15) !important;
    }
    
    /* Alerts (success/info) slide-in animation */
    .stAlert {
        animation: slideIn 0.5s ease-out;
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* Expander hover and smooth transition */
    .streamlit-expanderHeader {
        transition: background-color 0.3s ease, color 0.3s ease !important;
        border-radius: 5px;
    }
    .streamlit-expanderHeader:hover {
        background-color: rgba(150, 150, 150, 0.1) !important;
    }
    
    /* Sidebar smooth load */
    [data-testid="stSidebar"] {
        animation: slideRight 0.6s ease-out;
    }
    @keyframes slideRight {
        from { opacity: 0; transform: translateX(-30px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* Headers hover color pop */
    h3, h4 {
        transition: color 0.3s ease;
    }
    h3:hover, h4:hover {
        color: #4CAF50;
    }
    </style>
    """, unsafe_allow_html=True)

def get_table_download_link(df, filename):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}" style="text-decoration: none; padding: 10px 15px; background-color: #4CAF50; color: white; border-radius: 5px; font-weight: bold;">Download Cleaned CSV</a>'
    return href

def get_report_download_link(report_path):
    with open(report_path, "r", encoding="utf-8") as f:
        html = f.read()
    b64 = base64.b64encode(html.encode()).decode()
    href = f'<a href="data:text/html;base64,{b64}" download="cleaning_report.html" style="text-decoration: none; padding: 10px 15px; background-color: #008CBA; color: white; border-radius: 5px; font-weight: bold; margin-left: 10px;">Download HTML Report</a>'
    return href

def main():
    inject_custom_css()
    st.title("🧹 Smart Data Cleaning Assistant")
    st.markdown("Automate your data cleaning process: standardization, missing value imputation, outlier detection, and more.")
    
    st.sidebar.header("Configuration")
    missing_thresh = st.sidebar.slider("Missing Value Threshold (%)", 10, 90, 40) / 100.0
    outlier_method = st.sidebar.selectbox("Outlier Method", ["iqr", "zscore"])
    outlier_action = st.sidebar.selectbox("Outlier Action", ["flag", "remove"])
    
    config = {
        "missing_threshold": missing_thresh,
        "outlier_method": outlier_method,
        "outlier_action": outlier_action
    }
    
    uploaded_file = st.file_uploader("Upload your dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
                
            st.subheader("Raw Data Preview")
            st.dataframe(df.head())
            
            cleaner = DataCleaner(df, config=config)
            before_profile = cleaner.profile_data()
            initial_score = calculate_quality_score(df, df.shape[0], df.shape[1])
            
            st.markdown(f"### Data Quality Score (Before): **{initial_score}/100**")
            
            with st.expander("View Data Profile & Recommendations", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### Summary")
                    st.write(f"- **Rows:** {before_profile['rows']}")
                    st.write(f"- **Columns:** {before_profile['columns']}")
                    total_missing = sum(before_profile['missing_values'].values())
                    st.write(f"- **Total Missing Values:** {total_missing}")
                    
                with col2:
                    st.markdown("#### Recommendations")
                    recs = cleaner.recommend_actions()
                    if recs:
                        for rec in recs:
                            st.info(f"💡 {rec}")
                    else:
                        st.success("No major issues detected!")
                        
                st.markdown("#### 📊 Missing Values Distribution (Raw Data)")
                if sum(before_profile['missing_values'].values()) > 0:
                    st.bar_chart(df.isnull().sum())
                else:
                    st.success("No missing values found!")
            
            st.markdown("---")
            if st.button("🚀 Start Cleaning Pipeline", type="primary"):
                with st.spinner("Cleaning in progress..."):
                    cleaned_df, actions = cleaner.clean_data()
                    after_profile = cleaner.profile_data()
                    
                    final_score = calculate_quality_score(cleaned_df, df.shape[0], df.shape[1])
                    
                    st.success("Data successfully cleaned!")
                    
                    st.subheader("Cleaned Data Preview")
                    st.dataframe(cleaned_df.head())
                    st.markdown(f"### Data Quality Score (After): **{final_score}/100**")
                    
                    st.markdown("#### 📊 Cleaned Data Profile")
                    col_chart1, col_chart2 = st.columns(2)
                    with col_chart1:
                        st.markdown("**Missing Values Remaining:**")
                        st.bar_chart(cleaned_df.isnull().sum())
                    with col_chart2:
                        st.markdown("**Data Types:**")
                        dtype_counts = cleaned_df.dtypes.astype(str).value_counts()
                        st.bar_chart(dtype_counts)
                    
                    with st.expander("View Actions Taken"):
                        for act in actions:
                            st.write(f"✅ {act}")
                            
                    # Generate report
                    os.makedirs("output", exist_ok=True)
                    report_path = os.path.join("output", "report.html")
                    generate_html_report(before_profile, after_profile, actions, report_path)
                    
                    st.markdown("### Export Results")
                    st.markdown(
                        f"<div style='margin-top: 10px;'>{get_table_download_link(cleaned_df, 'cleaned_data.csv')} {get_report_download_link(report_path)}</div>", 
                        unsafe_allow_html=True
                    )
                    
        except Exception as e:
            st.error(f"Error processing file: {e}")

if __name__ == "__main__":
    main()
