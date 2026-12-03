import time
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from data_generator import (
    generate_transactions, MERCHANT_CATEGORIES, CARD_TYPES,
    DEVICE_TYPES, COUNTRIES,
)
from model import train_model, predict_transaction, batch_predict


# ---------------------------------------------------------------------
# Configuration and helpers
# ---------------------------------------------------------------------
st.set_page_config(page_title="AI Fraud Detection", page_icon="🛡️", layout="wide")

REAL_DATA_PATH = "data/creditcard.csv"
REAL_MODEL_PATH = "real_fraud_model.joblib"

st.markdown("""
<style>
[data-testid="stMetricValue"] {font-size:1.55rem;font-weight:700;}
.fraud-note {padding: .7rem 1rem; border-radius: .5rem; background: #fff1f0;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_real_artifact(path):
    return joblib.load(path)


@st.cache_data
def load_real_dataset(path):
    return pd.read_csv(path)


def real_test_metrics(df, artifact):
    """Recreate the same held-out test split used by compare_models.py."""
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    model = artifact["model"]
    scaler = artifact["scaler"]
    threshold = float(artifact["threshold"])

    X_test_scaled = scaler.transform(X_test[artifact["feature_columns"]])
    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "y_test": y_test.to_numpy(),
        "y_prob": probabilities,
        "test_rows": len(X_test),
        "fraud_rows": int(y_test.sum()),
    }


def predict_real_frame(frame, artifact, threshold):
    required = artifact["feature_columns"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "CSV is missing required feature columns: " + ", ".join(missing)
        )

    X = frame[required].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isnull().any().any():
        raise ValueError("The feature columns contain missing or non-numeric values.")

    X_scaled = artifact["scaler"].transform(X)
    probabilities = artifact["model"].predict_proba(X_scaled)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return predictions, probabilities


def show_confusion_matrix(matrix):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
defaults = {
    "mode": "Synthetic",
    "model": None,
    "scaler": None,
    "encoders": None,
    "iso": None,
    "df": None,
    "metrics": None,
    "real_artifact": None,
    "real_df": None,
    "real_metrics": None,
    "batch_df": None,
    "alert_log": [],
    "synthetic_model_type": "Random Forest",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------
# Header and sidebar
# ---------------------------------------------------------------------
st.title("🛡️ AI-Powered Fraud Detection System")
st.caption("Synthetic transaction simulation and real credit-card fraud analysis")

with st.sidebar:
    st.header("⚙️ Configuration")
    mode = st.radio(
        "Choose dataset mode",
        ["Synthetic", "Real Credit Card Dataset"],
        key="mode",
        help="Synthetic mode uses generated transactions. Real mode uses the Kaggle credit-card dataset and saved model.",
    )
    st.divider()

    if mode == "Synthetic":
        n_samples = st.slider("Training samples", 1000, 10000, 3000, 500)
        model_type = st.selectbox(
            "ML Model",
            ["Random Forest", "Gradient Boosting", "Logistic Regression", "XGBoost (GBM)"],
        )
        fraud_threshold = st.slider(
            "Fraud threshold", 0.10, 0.90, 0.50, 0.05,
            help="Transactions with predicted fraud probability at or above this value are flagged.",
        )
        if st.button("🚀 Train Synthetic Model", type="primary", use_container_width=True):
            with st.spinner("Generating synthetic transactions and training model..."):
                generated = generate_transactions(n=n_samples)
                clf, scaler, encoders, metrics, _, _ = train_model(generated, model_type)
                st.session_state.update({
                    "model": clf, "scaler": scaler, "encoders": encoders,
                    "df": generated, "metrics": metrics,
                    "synthetic_model_type": model_type,
                })
            st.success(f"Trained on {len(generated):,} synthetic transactions.")
            st.rerun()
        if st.session_state.model is not None:
            st.success(f"Synthetic model ready: {st.session_state.synthetic_model_type}")
            st.metric("Training ROC-AUC", f"{st.session_state.metrics['roc_auc']:.4f}")
            st.metric("Average Precision", f"{st.session_state.metrics['avg_precision']:.4f}")

    else:
        st.caption("Real dataset: data/creditcard.csv")
        if st.button("Load Real Dataset + Saved Model", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading dataset, model and held-out test metrics..."):
                    artifact = load_real_artifact(REAL_MODEL_PATH)
                    real_df = load_real_dataset(REAL_DATA_PATH)
                    metrics = real_test_metrics(real_df, artifact)
                    st.session_state.real_artifact = artifact
                    st.session_state.real_df = real_df
                    st.session_state.real_metrics = metrics
                st.success(f"Loaded {artifact.get('model_name', 'trained model')}.")
            except FileNotFoundError as exc:
                st.error(f"File not found: {exc}. Check that both files are in the project folder.")
            except Exception as exc:
                st.error(f"Could not load the real-data model: {exc}")

        artifact = st.session_state.real_artifact
        if artifact is not None:
            st.success(f"Real model ready: {artifact.get('model_name', 'Saved model')}")
            st.metric("Optimized starting threshold", f"{float(artifact['threshold']):.2f}")
            fraud_threshold = st.slider(
                "Prediction threshold", 0.01, 0.99,
                float(artifact["threshold"]), 0.01,
                help="Lower thresholds usually catch more fraud but may increase false alarms.",
                key="real_threshold",
            )
        else:
            fraud_threshold = 0.5


tabs = st.tabs([
    "📊 Dashboard", "🔎 Predict", "📁 Batch Upload",
    "🔴 Live Simulation", "📈 Model Analytics", "🚨 Alert Log",
])
tab1, tab2, tab3, tab4, tab5, tab6 = tabs


# ---------------------------------------------------------------------
# Tab 1 - Dashboard
# ---------------------------------------------------------------------
with tab1:
    st.subheader("Dataset Overview")
    if mode == "Synthetic":
        df = st.session_state.df
        if df is None:
            st.info("Choose Synthetic mode and train a model from the sidebar.")
        else:
            fraud = df[df["is_fraud"] == 1]
            legit = df[df["is_fraud"] == 0]
            total = len(df)
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Transactions", f"{total:,}")
            k2.metric("Fraudulent", f"{len(fraud):,}")
            k3.metric("Legitimate", f"{len(legit):,}")
            k4.metric("Fraud rate", f"{len(fraud)/total:.2%}")
            k5.metric("Average amount", f"${df['amount'].mean():.2f}")

            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots()
                df["is_fraud"].value_counts().sort_index().rename(
                    index={0: "Legitimate", 1: "Fraud"}
                ).plot(kind="bar", ax=ax)
                ax.set_title("Synthetic transaction classes")
                st.pyplot(fig)
                plt.close(fig)
            with c2:
                fig, ax = plt.subplots()
                df.groupby("hour")["is_fraud"].mean().plot(ax=ax)
                ax.set_title("Fraud rate by hour")
                ax.set_ylabel("Fraud rate")
                st.pyplot(fig)
                plt.close(fig)

            st.dataframe(df.head(500), use_container_width=True)
            st.download_button(
                "⬇️ Download synthetic dataset",
                df.to_csv(index=False).encode(),
                "synthetic_transactions.csv",
                "text/csv",
            )
    else:
        df = st.session_state.real_df
        if df is None:
            st.info("Click **Load Real Dataset + Saved Model** in the sidebar.")
        else:
            total = len(df)
            fraud_count = int(df["Class"].sum())
            legit_count = total - fraud_count
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Transactions", f"{total:,}")
            k2.metric("Fraudulent", f"{fraud_count:,}")
            k3.metric("Legitimate", f"{legit_count:,}")
            k4.metric("Fraud rate", f"{fraud_count/total:.3%}")
            k5.metric("Features", str(df.shape[1] - 1))

            st.info(
                "This is the public European cardholder benchmark dataset. "
                "V1–V28 are anonymized PCA-derived features; they are not ordinary customer fields."
            )
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots()
                df["Class"].value_counts().sort_index().rename(
                    index={0: "Legitimate", 1: "Fraud"}
                ).plot(kind="bar", ax=ax)
                ax.set_title("Real dataset class distribution")
                st.pyplot(fig)
                plt.close(fig)
            with c2:
                fig, ax = plt.subplots()
                df["Amount"].clip(upper=df["Amount"].quantile(0.99)).hist(
                    bins=40, ax=ax
                )
                ax.set_title("Transaction amount distribution (capped at 99th percentile)")
                ax.set_xlabel("Amount")
                st.pyplot(fig)
                plt.close(fig)

            st.write("Dataset preview")
            st.dataframe(df.head(100), use_container_width=True)
            st.download_button(
                "⬇️ Download source dataset",
                df.to_csv(index=False).encode(),
                "creditcard_dataset.csv",
                "text/csv",
            )


# ---------------------------------------------------------------------
# Tab 2 - Single prediction
# ---------------------------------------------------------------------
with tab2:
    st.subheader("🔎 Analyze a Transaction")
    if mode == "Synthetic":
        if st.session_state.model is None:
            st.info("Train a synthetic model first.")
        else:
            with st.form("synthetic_predict_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    amount = st.number_input("Amount ($)", 0.0, 50000.0, 250.0, 10.0)
                    hour = st.slider("Hour of day", 0, 23, 14)
                    day = st.selectbox("Day of week", list(range(7)))
                    merchant = st.selectbox("Merchant category", MERCHANT_CATEGORIES)
                with c2:
                    card = st.selectbox("Card type", CARD_TYPES)
                    device = st.selectbox("Device type", DEVICE_TYPES)
                    country = st.selectbox("Country", COUNTRIES)
                    distance = st.number_input("Distance from home (km)", 0.0, 5000.0, 10.0)
                with c3:
                    ip_risk = st.slider("IP risk score", 0.0, 1.0, 0.1, 0.01)
                    new_device = st.selectbox("New device?", [0, 1])
                    age = st.number_input("Account age (days)", 1, 3650, 365)
                    failed = st.number_input("Failed attempts last hour", 0, 20, 0)
                    tx_hour = st.number_input("Transactions last hour", 0, 50, 1)
                    tx_day = st.number_input("Transactions last day", 0, 200, 5)
                    amount_ratio = st.number_input("Amount vs user average", 0.0, 50.0, 1.0)
                submitted = st.form_submit_button("🔍 Analyze", type="primary")

            if submitted:
                transaction = {
                    "amount": amount, "hour": hour, "day_of_week": day,
                    "merchant_category": merchant, "card_type": card,
                    "device_type": device, "country": country,
                    "distance_from_home_km": distance,
                    "is_foreign_transaction": int(country != "US"),
                    "is_high_risk_country": int(country in ["NG", "RU", "CN"]),
                    "num_transactions_last_hour": tx_hour,
                    "num_transactions_last_day": tx_day,
                    "ip_risk_score": ip_risk, "is_new_device": new_device,
                    "account_age_days": age, "failed_attempts_last_hour": failed,
                    "amount_vs_user_avg": amount_ratio,
                }
                pred, probability, _ = predict_transaction(
                    transaction, st.session_state.model,
                    st.session_state.scaler, st.session_state.encoders
                )
                flagged = probability >= fraud_threshold
                a, b, c = st.columns(3)
                a.metric("Fraud probability", f"{probability:.2%}")
                b.metric("Decision", "FRAUD" if flagged else "LEGITIMATE")
                c.metric("Threshold", f"{fraud_threshold:.0%}")
                if flagged:
                    st.error("🚨 Transaction flagged for review.")
                else:
                    st.success("✅ Transaction classified as legitimate.")
                st.session_state.alert_log.append({
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": "Synthetic", "probability": probability,
                    "decision": "FRAUD" if flagged else "LEGITIMATE",
                })
    else:
        artifact = st.session_state.real_artifact
        if artifact is None:
            st.info("Load the real dataset and saved model from the sidebar first.")
        else:
            st.markdown(
                "The real benchmark uses **Time, V1–V28 and Amount**. "
                "Enter values from a compatible transaction row, or use the batch tab to score a CSV."
            )
            with st.form("real_predict_form"):
                time_value = st.number_input("Time", min_value=0.0, value=0.0)
                amount_value = st.number_input("Amount", min_value=0.0, value=100.0)
                feature_values = {}
                cols = st.columns(4)
                for index in range(1, 29):
                    with cols[(index - 1) % 4]:
                        feature_values[f"V{index}"] = st.number_input(
                            f"V{index}", value=0.0, format="%.6f", key=f"real_v{index}"
                        )
                real_submitted = st.form_submit_button("🔍 Analyze real-format transaction", type="primary")

            if real_submitted:
                row = {"Time": time_value, **feature_values, "Amount": amount_value}
                one_row = pd.DataFrame([row])
                try:
                    predictions, probabilities = predict_real_frame(
                        one_row, artifact, fraud_threshold
                    )
                    probability = float(probabilities[0])
                    flagged = bool(predictions[0])
                    a, b, c = st.columns(3)
                    a.metric("Fraud probability", f"{probability:.2%}")
                    b.metric("Decision", "FRAUD" if flagged else "LEGITIMATE")
                    c.metric("Threshold", f"{fraud_threshold:.0%}")
                    if flagged:
                        st.error("🚨 Flagged as potentially fraudulent. Review required.")
                    else:
                        st.success("✅ Classified as legitimate by the model.")
                    st.caption("This is a model score, not a guarantee that a transaction is safe or fraudulent.")
                    st.session_state.alert_log.append({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "mode": "Real dataset format", "probability": probability,
                        "decision": "FRAUD" if flagged else "LEGITIMATE",
                    })
                except Exception as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------
# Tab 3 - Batch scoring
# ---------------------------------------------------------------------
with tab3:
    st.subheader("📁 Batch Transaction Scoring")
    if mode == "Synthetic":
        if st.session_state.model is None:
            st.info("Train a synthetic model first.")
        else:
            uploaded = st.file_uploader("Upload synthetic-format transaction CSV", type=["csv"], key="synthetic_batch")
            if st.button("Use generated sample batch"):
                st.session_state.batch_df = generate_transactions(n=200)
            if uploaded is not None:
                st.session_state.batch_df = pd.read_csv(uploaded)
            batch_df = st.session_state.batch_df
            if batch_df is not None:
                try:
                    preds, probs = batch_predict(
                        batch_df.copy(), st.session_state.model,
                        st.session_state.scaler, st.session_state.encoders
                    )
                    result = batch_df.copy()
                    result["fraud_probability"] = probs
                    result["prediction"] = np.where(probs >= fraud_threshold, "FRAUD", "LEGITIMATE")
                    a, b, c = st.columns(3)
                    a.metric("Scored", len(result))
                    b.metric("Flagged", int((probs >= fraud_threshold).sum()))
                    c.metric("Flag rate", f"{(probs >= fraud_threshold).mean():.2%}")
                    st.dataframe(result, use_container_width=True)
                    st.download_button("Download predictions", result.to_csv(index=False).encode(), "synthetic_predictions.csv", "text/csv")
                except Exception as exc:
                    st.error(f"Could not score this file: {exc}")
    else:
        artifact = st.session_state.real_artifact
        if artifact is None:
            st.info("Load the real dataset and saved model from the sidebar first.")
        else:
            uploaded = st.file_uploader(
                "Upload a CSV with Time, V1–V28 and Amount columns",
                type=["csv"], key="real_batch"
            )
            if uploaded is not None:
                try:
                    batch = pd.read_csv(uploaded)
                    predictions, probabilities = predict_real_frame(
                        batch, artifact, fraud_threshold
                    )
                    result = batch.copy()
                    result["fraud_probability"] = probabilities
                    result["prediction"] = np.where(predictions == 1, "FRAUD", "LEGITIMATE")
                    a, b, c = st.columns(3)
                    a.metric("Transactions scored", f"{len(result):,}")
                    b.metric("Flagged", f"{int(predictions.sum()):,}")
                    c.metric("Flag rate", f"{predictions.mean():.2%}")
                    if "Class" in result.columns:
                        st.caption("The uploaded file includes Class labels; these are used only for optional evaluation below.")
                        actual = result["Class"].astype(int)
                        st.write({
                            "Precision": precision_score(actual, predictions, zero_division=0),
                            "Recall": recall_score(actual, predictions, zero_division=0),
                            "F1-score": f1_score(actual, predictions, zero_division=0),
                        })
                    st.dataframe(result, use_container_width=True)
                    st.download_button(
                        "Download scored transactions",
                        result.to_csv(index=False).encode(),
                        "real_credit_card_predictions.csv",
                        "text/csv",
                    )
                except Exception as exc:
                    st.error(f"Could not score this CSV: {exc}")


# ---------------------------------------------------------------------
# Tab 4 - Live simulation (synthetic mode only)
# ---------------------------------------------------------------------
with tab4:
    st.subheader("🔴 Live Transaction Stream Simulation")
    if mode != "Synthetic":
        st.info(
            "Live simulation is available in Synthetic mode. "
            "The real credit-card file is a historical benchmark dataset, not a live transaction feed."
        )
    elif st.session_state.model is None:
        st.info("Train a synthetic model first.")
    else:
        speed = st.slider("Transactions to simulate", 5, 50, 20)
        if st.button("▶️ Run Simulation", type="primary"):
            sim_df = generate_transactions(
                n=speed, random_state=int(np.random.randint(0, 9999))
            )
            predictions, probabilities = batch_predict(
                sim_df, st.session_state.model,
                st.session_state.scaler, st.session_state.encoders
            )
            feed = st.empty()
            chart = st.empty()
            rows = []
            for index, row in sim_df.iterrows():
                probability = float(probabilities[index])
                flagged = probability >= fraud_threshold
                rows.append({
                    "transaction": index + 1,
                    "amount": row["amount"],
                    "merchant": row["merchant_category"],
                    "country": row["country"],
                    "probability": probability,
                    "decision": "FRAUD" if flagged else "LEGITIMATE",
                })
                with feed.container():
                    st.dataframe(pd.DataFrame(rows).tail(8), use_container_width=True)
                with chart.container():
                    fig, ax = plt.subplots(figsize=(9, 2.5))
                    ax.bar(
                        [item["transaction"] for item in rows],
                        [item["probability"] for item in rows],
                    )
                    ax.axhline(fraud_threshold, linestyle="--")
                    ax.set_ylim(0, 1)
                    ax.set_ylabel("Fraud probability")
                    st.pyplot(fig)
                    plt.close(fig)
                time.sleep(0.08)
            flagged_count = sum(item["decision"] == "FRAUD" for item in rows)
            st.success(f"Simulation complete: {flagged_count}/{len(rows)} transactions flagged.")
            for item in rows:
                if item["decision"] == "FRAUD":
                    st.session_state.alert_log.append({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "mode": "Synthetic simulation",
                        "probability": item["probability"],
                        "decision": "FRAUD",
                    })


# ---------------------------------------------------------------------
# Tab 5 - Analytics
# ---------------------------------------------------------------------
with tab5:
    st.subheader("📈 Model Performance & Analytics")
    if mode == "Synthetic":
        metrics = st.session_state.metrics
        if metrics is None:
            st.info("Train a synthetic model first.")
        else:
            report = metrics["report"]
            a, b, c, d, e = st.columns(5)
            a.metric("Accuracy", f"{report['accuracy']:.2%}")
            c1 = report.get("1", {})
            b.metric("Precision (fraud)", f"{c1.get('precision', 0):.2%}")
            c.metric("Recall (fraud)", f"{c1.get('recall', 0):.2%}")
            d.metric("F1 (fraud)", f"{c1.get('f1-score', 0):.2%}")
            e.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
            st.metric("Average Precision", f"{metrics['avg_precision']:.4f}")
            st.markdown("**Confusion Matrix**")
            show_confusion_matrix(metrics["confusion_matrix"])
            fpr, tpr = metrics["roc_curve"]
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.4f}")
            ax.plot([0, 1], [0, 1], "k--")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            comp = pd.DataFrame(metrics["model_comparison"]).T
            st.write("Model comparison")
            st.dataframe(comp, use_container_width=True)
    else:
        metrics = st.session_state.real_metrics
        artifact = st.session_state.real_artifact
        if metrics is None or artifact is None:
            st.info("Load the real dataset and saved model from the sidebar first.")
        else:
            a, b, c, d, e = st.columns(5)
            a.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            b.metric("Precision (fraud)", f"{metrics['precision']:.2%}")
            c.metric("Recall (fraud)", f"{metrics['recall']:.2%}")
            d.metric("F1-score", f"{metrics['f1']:.2%}")
            e.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
            a2, b2, c2 = st.columns(3)
            a2.metric("PR-AUC / Average Precision", f"{metrics['pr_auc']:.4f}")
            b2.metric("Model", artifact.get("model_name", "Saved model"))
            c2.metric("Current threshold", f"{fraud_threshold:.2f}")
            st.caption(
                f"Metrics below are calculated on the held-out test partition "
                f"({metrics['test_rows']:,} rows; {metrics['fraud_rows']} fraud cases) "
                "using the saved model and its selected threshold."
            )
            show_confusion_matrix(metrics["confusion_matrix"])
            st.markdown("**Threshold behaviour**")
            st.write(
                "Changing the threshold updates prediction and batch-scoring decisions. "
                "The headline metrics above remain tied to the saved model's original threshold "
                "so they remain a reproducible test result."
            )
            st.warning(
                "The real model was trained using the split and preprocessing in compare_models.py. "
                "Do not retrain it on the full dataset before using this test evaluation."
            )


# ---------------------------------------------------------------------
# Tab 6 - Alert log
# ---------------------------------------------------------------------
with tab6:
    st.subheader("🚨 Transaction Alert Log")
    log = st.session_state.alert_log
    if not log:
        st.info("No transactions analyzed yet.")
    else:
        log_df = pd.DataFrame(log)
        fraud_alerts = log_df[log_df["decision"] == "FRAUD"]
        a, b, c = st.columns(3)
        a.metric("Transactions analyzed", len(log_df))
        b.metric("Fraud alerts", len(fraud_alerts))
        c.metric("Alert rate", f"{len(fraud_alerts)/len(log_df):.2%}")
        st.dataframe(log_df, use_container_width=True)
        st.download_button(
            "⬇️ Export alert log",
            log_df.to_csv(index=False).encode(),
            "fraud_alert_log.csv",
            "text/csv",
        )
        if st.button("🗑️ Clear alert log"):
            st.session_state.alert_log = []
            st.rerun()
