from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "saved"
RESULT_DIR = ROOT / "outputs" / "model_results"
FIG_DIR = ROOT / "outputs" / "figures"


def train_sales_regression():
    df = pd.read_csv(ROOT / "data" / "Month_Value_1.csv")
    df["Period"] = pd.to_datetime(df["Period"], format="%d.%m.%Y", errors="coerce")
    df = df.dropna(subset=["Period", "Revenue"]).sort_values("Period")
    features = ["Sales_quantity", "Average_cost", "The_average_annual_payroll_of_the_region"]
    X = df[features]
    y = df["Revenue"]
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "R2": float(r2_score(y_test, predictions)) if len(y_test) > 1 else None,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "sales_regression.joblib")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(y_test.values, label="Actual")
    plt.plot(predictions, label="Predicted")
    plt.title("Monthly Revenue: Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sales_actual_vs_predicted.png", dpi=150)
    plt.close()
    pd.DataFrame({"actual": y_test.values, "predicted": predictions}).to_csv(
        RESULT_DIR / "sales_predictions.csv", index=False
    )
    return metrics


def train_churn_classification():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "telecom_churn.csv")
    target = "Churn"
    X = df.drop(columns=[target])
    y = df[target]
    numeric = X.columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    joblib.dump(model, MODEL_DIR / "telecom_churn_classifier.joblib")

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks([0, 1], ["No churn", "Churn"])
    plt.yticks([0, 1], ["No churn", "Churn"])
    plt.title("Telecom Churn Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "churn_confusion_matrix.png", dpi=150)
    plt.close()
    return metrics


def train_shopper_classification():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "online_shoppers_intention.csv")
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].astype(int)
    categorical = X.select_dtypes(include=["object", "string", "bool"]).columns.tolist()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    joblib.dump(model, MODEL_DIR / "shopper_classifier.joblib")
    cm = confusion_matrix(y_test, predictions)
    pd.DataFrame(cm).to_csv(RESULT_DIR / "shopper_confusion_matrix.csv", index=False, header=False)
    return metrics


def train_customer_segmentation():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "Mall_Customers.csv")
    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    X = df[features]
    scaled = StandardScaler().fit_transform(X)
    silhouette = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
        silhouette[k] = float(silhouette_score(scaled, labels))
    best_k = max(silhouette, key=silhouette.get)
    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    scaler = StandardScaler().fit(X)
    joblib.dump({"model": model, "scaler": scaler, "features": features}, MODEL_DIR / "customer_segments.joblib")
    df = df.assign(Cluster=labels)
    df.to_csv(RESULT_DIR / "customer_segments.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"], c=df["Cluster"], cmap="viridis")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.title(f"Customer Segments (k={best_k})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "customer_segments.png", dpi=150)
    plt.close()
    return {"best_k": best_k, "silhouette_scores": silhouette, "rows": int(len(df))}
