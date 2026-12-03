import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

st.set_page_config(
    page_title="Random Forest Classifier Studio",
    page_icon="🌲",
    layout="wide"
)

st.title("🌲 Random Forest Classifier Studio")
st.caption("Predictive Maintenance | Supervised Machine Learning")

if "model_bundle" not in st.session_state:
    st.session_state.model_bundle = None
if "training_summary" not in st.session_state:
    st.session_state.training_summary = None

# ---------------- Sidebar: upload and settings ----------------
st.sidebar.header("1. Dataset")
uploaded_file = st.sidebar.file_uploader("Upload a CSV dataset", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file in the sidebar to begin.")
    st.markdown("""
    ### Project workflow
    1. Upload and inspect a labelled dataset.
    2. Select the target column.
    3. Review preprocessing and class balance.
    4. Configure and train a Random Forest classifier.
    5. Evaluate the model and predict on new data.
    """)
    st.stop()

try:
    raw_data = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if raw_data.empty:
    st.error("The uploaded CSV is empty.")
    st.stop()

if raw_data.columns.duplicated().any():
    st.error("The CSV contains duplicate column names. Rename columns so each is unique.")
    st.stop()

target = st.sidebar.selectbox(
    "Select target column",
    options=list(raw_data.columns),
    index=len(raw_data.columns) - 1
)

# ---------------- Tabs ----------------
tab_data, tab_pre, tab_train, tab_predict = st.tabs([
    "📁 Dataset", "🧹 Preprocessing", "🌲 Model Training", "🎯 Prediction Studio"
])

# ---------------- Dataset tab ----------------
with tab_data:
    st.header("1. Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw_data.shape[0]:,}")
    c2.metric("Columns", f"{raw_data.shape[1]:,}")
    c3.metric("Duplicate rows", f"{int(raw_data.duplicated().sum()):,}")
    c4.metric("Missing cells", f"{int(raw_data.isna().sum().sum()):,}")

    st.subheader("Dataset preview")
    st.dataframe(raw_data.head(10), use_container_width=True)

    st.subheader("Column information")
    info_df = pd.DataFrame({
        "Column": raw_data.columns,
        "Data type": [str(t) for t in raw_data.dtypes],
        "Missing values": [int(raw_data[c].isna().sum()) for c in raw_data.columns],
        "Unique values": [int(raw_data[c].nunique(dropna=True)) for c in raw_data.columns]
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Target class distribution")
    target_counts = raw_data[target].value_counts(dropna=False).rename_axis("Class").reset_index(name="Records")
    target_counts["Class"] = target_counts["Class"].astype(str)
    fig_dist = px.bar(
        target_counts, x="Class", y="Records",
        title=f"Distribution of {target}",
        text="Records"
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Descriptive statistics")
    st.dataframe(raw_data.describe(include="all").transpose(), use_container_width=True)

# ---------------- Preprocessing tab ----------------
with tab_pre:
    st.header("2. Automated Preprocessing Pipeline")
    st.write("Choose how missing values and categorical features will be handled during model training.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        encoding = st.selectbox("Categorical encoding", ["One-Hot Encoding", "Ordinal Encoding"])
    with col_b:
        numeric_strategy = st.selectbox("Numerical imputation", ["Median", "Mean"])
    with col_c:
        categorical_strategy = st.selectbox("Categorical imputation", ["Most Frequent", "Constant"])

    cleaned = raw_data.drop_duplicates().copy()
    original_rows = len(raw_data)
    duplicates_removed = original_rows - len(cleaned)
    missing_target = int(cleaned[target].isna().sum())
    cleaned = cleaned.dropna(subset=[target]).copy()
    X_all = cleaned.drop(columns=[target])
    y_all = cleaned[target]

    numeric_cols = X_all.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X_all.select_dtypes(exclude=np.number).columns.tolist()
    missing_feature_cells = int(X_all.isna().sum().sum())
    class_counts = y_all.value_counts()

    if len(class_counts) > 1 and class_counts.min() > 0:
        imbalance_ratio = float(class_counts.max() / class_counts.min())
        if imbalance_ratio >= 10:
            warning = f"Severe class imbalance detected ({imbalance_ratio:.2f}:1). Consider balanced class weights."
        elif imbalance_ratio >= 3:
            warning = f"Moderate class imbalance detected ({imbalance_ratio:.2f}:1)."
        else:
            warning = "No severe class imbalance detected by the application's thresholds."
    else:
        imbalance_ratio = None
        warning = "Only one target class remains. Classification requires at least two classes."

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cleaned rows", f"{len(cleaned):,}")
    m2.metric("Features", f"{len(numeric_cols) + len(categorical_cols):,}")
    m3.metric("Duplicates dropped", f"{duplicates_removed:,}")
    m4.metric("Missing feature cells", f"{missing_feature_cells:,}")

    st.info(warning)
    report = pd.DataFrame({
        "Preprocessing item": [
            "Original rows", "Cleaned rows", "Duplicates dropped",
            "Rows with missing target removed", "Numerical features",
            "Categorical features", "Missing feature cells",
            "Encoding method", "Numerical imputation",
            "Categorical imputation", "Class imbalance ratio"
        ],
        "Result": [
            original_rows, len(cleaned), duplicates_removed, missing_target,
            len(numeric_cols), len(categorical_cols), missing_feature_cells,
            encoding, numeric_strategy, categorical_strategy,
            f"{imbalance_ratio:.2f}:1" if imbalance_ratio is not None else "Not available"
        ]
    })
    st.subheader("Preprocessing summary")
    st.dataframe(report, hide_index=True, use_container_width=True)
    st.subheader("Cleaned dataset preview (duplicates and missing targets removed)")
    st.dataframe(cleaned.head(10), use_container_width=True)
    st.caption("Note: this tab analyses the data and selected settings. Actual imputation and encoding are fitted on training data during model training, avoiding test-data leakage.")

# ---------------- Training tab ----------------
with tab_train:
    st.header("3. Random Forest Model Training")
    st.write("Configure the train/test split and Random Forest hyperparameters.")

    a, b, c, d = st.columns(4)
    with a:
        test_size = st.slider("Test dataset size", 0.10, 0.40, 0.20, 0.05)
    with b:
        n_estimators = st.slider("Number of trees", 50, 500, 200, 50)
    with c:
        max_depth_ui = st.slider("Maximum depth (0 = unlimited)", 0, 50, 0, 1)
    with d:
        balanced = st.checkbox("Use class-balanced weights", value=True)

    if st.button("🚀 Train Random Forest Model", type="primary", use_container_width=True):
        train_data = raw_data.drop_duplicates().dropna(subset=[target]).copy()
        X = train_data.drop(columns=[target])
        y = train_data[target]

        if y.nunique() < 2:
            st.error("The target must contain at least two classes.")
        elif X.shape[1] == 0:
            st.error("No input features are available.")
        elif y.value_counts().min() < 2:
            st.error("Each target class needs at least two records for a stratified split.")
        else:
            numeric_features = X.select_dtypes(include=np.number).columns.tolist()
            categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

            transformers = []
            if numeric_features:
                numeric_pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy=numeric_strategy.lower()))
                ])
                transformers.append(("numeric", numeric_pipe, numeric_features))

            if categorical_features:
                cat_imputer = (
                    SimpleImputer(strategy="most_frequent")
                    if categorical_strategy == "Most Frequent"
                    else SimpleImputer(strategy="constant", fill_value="Missing")
                )
                encoder = (
                    OneHotEncoder(handle_unknown="ignore")
                    if encoding == "One-Hot Encoding"
                    else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                )
                categorical_pipe = Pipeline([
                    ("imputer", cat_imputer),
                    ("encoder", encoder)
                ])
                transformers.append(("categorical", categorical_pipe, categorical_features))

            preprocessor = ColumnTransformer(transformers=transformers)

            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                classifier = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=None if max_depth_ui == 0 else max_depth_ui,
                    random_state=42,
                    class_weight="balanced" if balanced else None,
                    n_jobs=-1
                )
                model = Pipeline([
                    ("preprocessor", preprocessor),
                    ("classifier", classifier)
                ])

                with st.spinner("Training the Random Forest model..."):
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                accuracy = accuracy_score(y_test, predictions)
                precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
                recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
                f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

                labels = model.named_steps["classifier"].classes_
                cm = confusion_matrix(y_test, predictions, labels=labels)
                cm_df = pd.DataFrame(
                    cm,
                    index=[f"Actual {x}" for x in labels],
                    columns=[f"Predicted {x}" for x in labels]
                )

                feature_names = model.named_steps["preprocessor"].get_feature_names_out()
                importances = model.named_steps["classifier"].feature_importances_
                importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importances
                }).sort_values("Importance", ascending=False).head(15)

                st.session_state.model_bundle = {
                    "model": model,
                    "columns": X.columns.tolist(),
                    "target": target
                }
                st.session_state.training_summary = {
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "report": classification_report(y_test, predictions, zero_division=0),
                    "confusion": cm_df,
                    "importance": importance_df
                }
                st.success("Model trained successfully.")

            except Exception as exc:
                st.error(f"Training failed: {exc}")

    if st.session_state.training_summary is not None:
        result = st.session_state.training_summary
        st.subheader("Model performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{result['accuracy']:.4f}")
        m2.metric("Weighted precision", f"{result['precision']:.4f}")
        m3.metric("Weighted recall", f"{result['recall']:.4f}")
        m4.metric("Weighted F1-score", f"{result['f1']:.4f}")

        st.subheader("Classification report")
        st.code(result["report"])
        st.subheader("Confusion matrix")
        st.dataframe(result["confusion"], use_container_width=True)
        st.subheader("Feature importance")
        fig_imp = px.bar(
            result["importance"].sort_values("Importance"),
            x="Importance", y="Feature", orientation="h",
            title="Top feature importances"
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("Weighted metrics can hide weak performance on a minority class. Review the per-class report, especially recall for the failure class.")

# ---------------- Prediction tab ----------------
with tab_predict:
    st.header("4. Prediction Studio")
    st.write("Upload a new CSV containing the same input feature columns used during training.")

    if st.session_state.model_bundle is None:
        st.warning("Train a model in the Model Training tab before generating predictions.")
    else:
        new_file = st.file_uploader(
            "Upload new data CSV",
            type=["csv"],
            key="prediction_upload"
        )
        if new_file is not None:
            try:
                new_data = pd.read_csv(new_file)
                bundle = st.session_state.model_bundle
                expected = bundle["columns"]
                missing = [col for col in expected if col not in new_data.columns]
                if missing:
                    st.error(f"Missing required feature columns: {missing}")
                else:
                    prediction_input = new_data[expected]
                    model = bundle["model"]
                    predicted = model.predict(prediction_input)
                    output = prediction_input.copy()
                    output["Predicted Class"] = predicted

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(prediction_input)
                        output["Prediction Confidence"] = probabilities.max(axis=1)

                    st.dataframe(output, use_container_width=True)
                    csv_bytes = output.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download predictions as CSV",
                        data=csv_bytes,
                        file_name="random_forest_predictions.csv",
                        mime="text/csv"
                    )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("Random Forest Classifier Studio | Educational synthetic-data demonstration")
