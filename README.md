# Random Forest Classifier Studio — Streamlit Edition

Educational predictive-maintenance project using supervised learning and a Random Forest classifier.

## Files
- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `synthetic_predictive_maintenance_demo.csv` — optional synthetic demo dataset (if included in this folder)

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL printed in the terminal (usually `http://localhost:8501`).
6. Upload a labelled CSV in the sidebar and select the target column.

## Deploy for a shareable teacher link
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and optionally the demo CSV.
2. Visit https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app**.
4. Select your repository, branch (usually `main`), and main file path `app.py`.
5. Deploy. Streamlit Community Cloud will provide a `*.streamlit.app` URL.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## Application tabs
- Dataset: upload, preview, data summary, descriptive statistics, target distribution.
- Preprocessing: duplicate removal, missing-value summary, feature-type identification, class imbalance warning, selected imputation/encoding settings.
- Model Training: stratified train/test split, preprocessing pipeline, Random Forest training, metrics, classification report, confusion matrix, feature importance.
- Prediction Studio: prediction on new data and CSV download.

## Machine-learning details
- Learning type: supervised learning
- Task: binary or multiclass classification depending on the selected target
- Algorithm: RandomForestClassifier
- Preprocessing: SimpleImputer, OneHotEncoder or OrdinalEncoder, ColumnTransformer, Pipeline
- Evaluation: accuracy, weighted precision, weighted recall, weighted F1-score, classification report, confusion matrix

## Important note about the sample data
The included predictive-maintenance CSV is synthetic and generated for educational demonstration. It is not real factory data, and scores obtained from it should not be claimed as real-world industrial performance.

For predictive use, select a target column that contains known labels. New prediction files must contain all input feature columns used during training; they do not need to contain the target column.
