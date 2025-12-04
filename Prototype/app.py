import streamlit as st
import pandas as pd
import os
import shutil
import zipfile
import io
import subprocess
import sys
import json
import re
import time
import plotly.express as px
import google.generativeai as genai
import importlib.util

# --- Configuration & Styles ---
st.set_page_config(
    page_title="AutoML AI Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "Modern/Glass" look
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background: linear-gradient(45deg, #4F46E5, #7C3AED);
        color: white;
        border: none;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 4px 14px 0 rgba(124, 58, 237, 0.5);
        transform: translateY(-1px);
    }
    div[data-testid="stExpander"] {
        background-color: #1f2937;
        border-radius: 10px;
        border: 1px solid #374151;
    }
    h1, h2, h3 {
        color: #e0e7ff;
    }
    .metric-card {
        background-color: #1f2937;
        border: 1px solid #374151;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #818cf8;
    }
    .metric-label {
        font-size: 12px;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

def setup_gemini(api_key):
    if not api_key:
        return False
    try:
        genai.configure(api_key=api_key)
        return True
    except Exception as e:
        st.error(f"API Key Error: {e}")
        return False

def install_missing_libraries(code, status_container):
    """
    Scans the generated code for common ML libraries and installs them if missing.
    """
    # Map import names to pip package names
    # Add more as needed
    library_map = {
        'xgboost': 'xgboost',
        'lightgbm': 'lightgbm',
        'catboost': 'catboost',
        'seaborn': 'seaborn',
        'matplotlib': 'matplotlib',
        'sklearn': 'scikit-learn',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'joblib': 'joblib'
    }
    
    installed_any = False
    
    for import_name, package_name in library_map.items():
        # specific check for "import xgboost" or "from xgboost"
        if re.search(f"import {import_name}", code) or re.search(f"from {import_name}", code):
            # Check if installed
            spec = importlib.util.find_spec(import_name)
            if spec is None:
                status_container.write(f"📦 Installing missing library: {package_name}...")
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
                    installed_any = True
                except subprocess.CalledProcessError:
                    status_container.error(f"Failed to install {package_name}")
    
    if installed_any:
        status_container.write("Dependencies installed successfully.")

def generate_code_with_llm(api_key, user_prompt, df_head, columns, target_col):
    """
    Uses Gemini to generate the training script.
    """
    
    # MODIFIED PROMPT: Added instruction to handle small data and suppress warnings
    system_prompt = f"""
    You are an expert Python Data Scientist. 
    Your goal is to write a complete, runnable Python script ('train.py') to train a machine learning model.
    
    CONTEXT:
    - User Goal: "{user_prompt}"
    - Target Column: "{target_col}"
    - Dataset Columns: {columns}
    - Data Preview (first 5 rows): 
    {df_head.to_string()}
    
    REQUIREMENTS:
    1. Load the data from 'dataset.csv'.
    2. Perform necessary preprocessing (handle NaNs, encoding) using sklearn pipelines.
    3. Choose the BEST model based on the User Goal.
       - IMPORTANT: Check the dataset size in the preview. 
       - If rows < 1000: Prefer RandomForest, LinearRegression, or SVR. Boosting (XGBoost/LightGBM) often overfits small data.
       - If you DO use LightGBM/XGBoost on small data, you MUST set `min_child_samples` or `min_samples_leaf` to a low value (e.g., 5 or 10) to avoid "No further splits" warnings.
       - You CAN use external libraries (xgboost, lightgbm), the environment will auto-install them.
    4. Perform a train/test split.
    5. Train the model.
    6. Calculate metrics: Accuracy/F1 for classification, RMSE/R2 for regression.
    7. SAVE the trained model to 'model.joblib'.
    8. SAVE the metrics to a JSON file named 'metrics.json'. Format: {{"accuracy": 0.95, "f1": 0.94}} etc.
    9. PRINT status messages to stdout so the user knows what's happening.
    10. SILENCE WARNINGS: Include `import warnings; warnings.filterwarnings('ignore')` at the top.
    11. The code must be error-free and self-contained.
    
    OUTPUT FORMAT:
    Return ONLY the python code block. Do not include markdown backticks like ```python. Just the raw code.
    """

    # List of likely model names to try in order
    candidate_models = [
        'gemini-2.5-flash',
        'gemini-2.0-flash',
        'gemini-1.5-pro',
        'gemini-1.5-flash',
        'gemini-pro'
    ]

    last_error = None

    for model_name in candidate_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(system_prompt)
            code = response.text
            code = code.replace("```python", "").replace("```", "")
            return code
        except Exception as e:
            last_error = e
            continue 
    
    st.error(f"All model attempts failed. Last error: {last_error}")
    return None

def run_training_process(project_dir, code):
    """
    Writes the code to train.py and executes it via subprocess.
    """
    train_path = os.path.join(project_dir, "train.py")
    with open(train_path, "w") as f:
        f.write(code)
        
    # Execute
    try:
        # Pass just "train.py" because we set cwd=project_dir
        result = subprocess.run(
            [sys.executable, "train.py"], 
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=600 # Increased timeout to 10 mins to account for installation time
        )
        return result
    except Exception as e:
        return str(e)

# --- Main App Layout ---

def main():
    st.sidebar.title("⚙️ Configuration")
    
    # 1. API Key Input
    api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Get one from Google AI Studio")
    
    st.title("⚡ AutoML Agent")
    st.markdown("### Prompt-to-Model Pipeline")
    st.markdown("Upload data, describe your goal, and let the AI write and train the model for you.")

    # 2. Data Upload
    uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])
    
    if uploaded_file:
        # Load Data
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
            
            with st.expander("📊 Data Preview", expanded=True):
                st.dataframe(df.head(), use_container_width=True)
                
            # 3. Setup Training
            col1, col2 = st.columns(2)
            with col1:
                target_col = st.selectbox("Select Target Column", df.columns)
            with col2:
                task_type = st.selectbox("Task Type", ["Classification", "Regression", "Clustering"])
                
            user_prompt = st.text_area(
                "Describe your model", 
                value=f"Train a {task_type} model to predict '{target_col}'. Optimize for accuracy and handle class imbalance.",
                height=100
            )
            
            start_btn = st.button("🚀 Initialize Agent & Train")
            
            if start_btn:
                if not api_key:
                    st.error("Please enter a Gemini API Key in the sidebar.")
                    return
                    
                status_container = st.status("🤖 AI Agent Working...", expanded=True)
                
                # --- Step 1: Create Workspace ---
                status_container.write("Creating isolated environment...")
                project_dir = f"automl_project_{int(time.time())}"
                os.makedirs(project_dir, exist_ok=True)
                
                # Save CSV to workspace
                csv_path = os.path.join(project_dir, "dataset.csv")
                df.to_csv(csv_path, index=False)
                
                # --- Step 2: Generate Code ---
                status_container.write("Analyzing schema & generating Python code...")
                setup_gemini(api_key)
                generated_code = generate_code_with_llm(
                    api_key, 
                    user_prompt, 
                    df.head(), 
                    list(df.columns), 
                    target_col
                )
                
                if generated_code:
                    status_container.write("Code generated successfully.")
                    
                    # --- Step 3: Check & Install Dependencies ---
                    status_container.write("Checking dependencies...")
                    install_missing_libraries(generated_code, status_container)
                    
                    with st.expander("View Generated Code"):
                        st.code(generated_code, language='python')
                        
                    # --- Step 4: Execute Training ---
                    status_container.write("Executing training script...")
                    result = run_training_process(project_dir, generated_code)
                    
                    if isinstance(result, subprocess.CompletedProcess):
                        if result.returncode == 0:
                            status_container.update(label="✅ Training Complete!", state="complete", expanded=False)
                            
                            # --- Step 5: Results Dashboard ---
                            st.divider()
                            st.subheader("📈 Model Performance")
                            
                            # Load Metrics
                            metrics_path = os.path.join(project_dir, "metrics.json")
                            if os.path.exists(metrics_path):
                                with open(metrics_path, "r") as f:
                                    metrics = json.load(f)
                                
                                # Display Metrics Cards
                                cols = st.columns(len(metrics))
                                for idx, (key, value) in enumerate(metrics.items()):
                                    with cols[idx]:
                                        st.markdown(f"""
                                        <div class="metric-card">
                                            <div class="metric-label">{key}</div>
                                            <div class="metric-value">{round(value, 4) if isinstance(value, float) else value}</div>
                                        </div>
                                        """, unsafe_allow_html=True)
                            else:
                                st.warning("Training finished but no metrics.json found.")

                            # Show Training Logs
                            with st.expander("View Training Logs"):
                                st.text(result.stdout)
                            
                            # --- Step 6: Download ---
                            st.subheader("📦 Download Artifacts")
                            
                            # Create Zip
                            zip_buffer = io.BytesIO()
                            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                                for root, _, files in os.walk(project_dir):
                                    for file in files:
                                        zf.write(os.path.join(root, file), file)
                            
                            st.download_button(
                                label="Download Full Project (.zip)",
                                data=zip_buffer.getvalue(),
                                file_name="automl_model_package.zip",
                                mime="application/zip"
                            )
                            
                        else:
                            status_container.update(label="❌ Training Failed", state="error")
                            st.error("Runtime Error in Generated Script:")
                            st.code(result.stderr)
                    else:
                        st.error(f"Execution Error: {result}")
                else:
                    status_container.update(label="❌ Generation Failed", state="error")

        except Exception as e:
            st.error(f"Error processing file: {e}")

if __name__ == "__main__":
    main()
