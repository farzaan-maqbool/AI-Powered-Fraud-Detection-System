# 🛡️ AI-Powered Fraud Detection System

An interactive machine learning application designed to identify potentially fraudulent financial transactions, analyze transaction patterns, and evaluate fraud detection models using Python and Streamlit.

## 📌 Overview

The AI-Powered Fraud Detection System uses machine learning techniques to classify financial transactions as legitimate or potentially fraudulent.

The project combines synthetic transaction generation with experiments on a real-world credit card fraud dataset. It includes model comparison, fraud probability scoring, batch prediction, anomaly detection, and an interactive dashboard.

## 🎯 Objectives

- Detect potentially fraudulent financial transactions.
- Analyze transaction characteristics and suspicious patterns.
- Compare different machine learning classification algorithms.
- Evaluate models using appropriate classification metrics.
- Provide an interactive interface for transaction analysis.
- Demonstrate the use of machine learning in financial fraud detection.

## ✨ Features

- **Multiple ML Models:** Random Forest, Logistic Regression, Gradient Boosting, and XGBoost.
- **Anomaly Detection:** Isolation Forest for identifying unusual transaction patterns.
- **Fraud Prediction:** Analyze individual transactions and estimate fraud probability.
- **Batch Scoring:** Upload CSV files for multiple transaction predictions.
- **Live Simulation:** Generate simulated transaction streams for demonstration.
- **Model Analytics:** Evaluate models using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
- **Confusion Matrix:** Visualize true positives, true negatives, false positives, and false negatives.
- **Model Comparison:** Compare the performance of different classification algorithms.
- **Alert Log:** Maintain a session history of analyzed transactions.

## 🧠 Machine Learning Models

The project explores the following algorithms:

| Model | Purpose |
|---|---|
| Random Forest | Ensemble-based classification |
| Logistic Regression | Binary classification |
| Gradient Boosting | Sequential ensemble learning |
| XGBoost | Optimized gradient boosting |
| Isolation Forest | Anomaly detection |

## 📊 Dataset

The project uses two types of data:

### 1. Synthetic Transaction Data
Generated using `data_generator.py` to simulate financial transactions with different behavioral and risk-related characteristics.

### 2. Credit Card Fraud Detection Dataset
A publicly available dataset from Kaggle containing anonymized credit card transactions.

Dataset characteristics:
- 284,807 transactions
- 492 fraudulent transactions
- 284,315 legitimate transactions
- 31 columns, including the target variable `Class`
- Highly imbalanced classification data

**Target variable:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

The dataset contains anonymized PCA-transformed features (`V1`–`V28`), along with transaction time and amount.

**Dataset source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset is not included in this repository. Download it separately and place `creditcard.csv` inside the `fraud-detection/data/` directory.

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning & Data Science
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

### Data Visualization
- Matplotlib
- Seaborn

### Application
- Streamlit

### Development Tools
- Visual Studio Code
- Git
- GitHub

## 📁 Project Structure

```text
AI-Powered-Fraud-Detection-System/
│
├── README.md
├── .gitignore
│
└── fraud-detection/
    │
    ├── app.py
    ├── model.py
    ├── data_generator.py
    ├── compare_models.py
    ├── evaluate_real_dataset.py
    ├── inspect_dataset.py
    ├── model_artifacts.pkl
    ├── real_fraud_model.joblib
    ├── requirements.txt
    │
    └── data/
        └── creditcard.csv    # Download separately from Kaggle
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/farzaan-maqbool/AI-Powered-Fraud-Detection-System.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Powered-Fraud-Detection-System/fraud-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle.

Create a `data` folder inside `fraud-detection` and place the downloaded `creditcard.csv` file inside it.

### 7. Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

## 📈 Model Evaluation

The models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Proportion of predicted fraud cases that are actually fraud |
| Recall | Proportion of actual fraud cases correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes |
| PR-AUC | Evaluates precision-recall performance, especially useful for imbalanced datasets |

## 📌 Important Notes

- The synthetic data generator is intended for simulation and demonstration.
- The Kaggle dataset contains historical anonymized transactions, not a live transaction feed.
- The live simulation feature generates simulated transactions; it does not connect to a banking system.
- Fraud predictions are model-based estimates and should not be treated as confirmed fraud.
- Model performance depends on the dataset, preprocessing, decision threshold, and evaluation method.

## 👨‍💻 Author

**Farzaan Maqbool**

B.Tech Computer Science and Engineering Student

GitHub: [farzaan-maqbool](https://github.com/farzaan-maqbool)

---

⭐ If you find this project useful, consider giving the repository a star!
