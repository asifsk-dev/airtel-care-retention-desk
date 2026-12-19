import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
CONTACT_COST = 500
RETAIN_RATE = 0.35
RETAINED_VALUE = 4800

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
    "usage_change_pct", "usage_3m_avg_gb",
]
CATEGORICAL_FEATURES = ["line", "contract"]

os.makedirs("outputs", exist_ok=True)


def make_model(model) -> object:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def plain_lr() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=SEED)


def score_predictions(y_true: pd.Series, probability: np.ndarray) -> dict:
    predicted = (probability >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "roc_auc": roc_auc_score(y_true, probability),
    }


def make_threshold_table(probability: np.ndarray, y_true: np.ndarray, contact_cost: int) -> pd.DataFrame:
    rows = []

    for threshold in np.round(np.arange(0.10, 0.701, 0.05), 2):
        contacted = probability >= threshold
        tp = int(np.sum(contacted & (y_true == 1)))
        fp = int(np.sum(contacted & (y_true == 0)))
        fn = int(np.sum(~contacted & (y_true == 1)))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        net_value = tp * RETAIN_RATE * RETAINED_VALUE - (tp + fp) * contact_cost

        rows.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_value, 2),
        })

    return pd.DataFrame(rows)


features_df = pd.read_csv("outputs/subscriber_features.csv")
features_df["tickets_90d"] = features_df["tickets_90d"].fillna(0)
features_df["high_priority_tickets"] = features_df["high_priority_tickets"].fillna(0)

X = pd.get_dummies(
    features_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], columns=CATEGORICAL_FEATURES, drop_first=True
).astype(float)
y = features_df["churned"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

lazy_predictions = np.zeros(len(y_test))
split_info = {
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(accuracy_score(y_test, lazy_predictions)),
    "lazy_recall": float(recall_score(y_test, lazy_predictions, zero_division=0)),
}

scan_df = features_df[NUMERIC_FEATURES].copy()
scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(scan_df["avg_resolution_hours"].median())
scan_df["retention_offer_declined"] = features_df["retention_offer_declined"]
scan_df["cancellation_reason"] = features_df["cancellation_reason"].notna().astype(int)

leakage_scan = []
for column in scan_df.columns:
    auc = roc_auc_score(y, scan_df[column])
    auc = max(auc, 1 - auc)
    leakage_scan.append({"feature": column, "single_feature_auc": round(auc, 4), "flagged": bool(auc >= 0.90)})

leakage_scan_df = pd.DataFrame(leakage_scan)
leakage_scan_df.to_csv("outputs/leakage_scan.csv", index=False)
print(leakage_scan_df.to_string(index=False))

X_with_leaks = X.copy()
X_with_leaks["retention_offer_declined"] = features_df["retention_offer_declined"].astype(float)
X_with_leaks["cancellation_reason"] = features_df["cancellation_reason"].notna().astype(float)

leakage_models = []
for variant, data in [("clean", X), ("with_leaks", X_with_leaks)]:
    train_rows = data.loc[X_train.index]
    test_rows = data.loc[X_test.index]

    model = make_model(plain_lr()).fit(train_rows, y_train)
    test_auc = roc_auc_score(y_test, model.predict_proba(test_rows)[:, 1])

    coefficients = np.abs(model[-1].coef_[0])
    largest = coefficients.max()
    others = np.delete(coefficients, coefficients.argmax())

    leakage_models.append({
        "variant": variant,
        "test_auc": round(test_auc, 4),
        "largest_abs_coefficient": round(largest, 4),
        "median_abs_other_coefficients": round(float(np.median(others)), 4),
    })

leakage_models_df = pd.DataFrame(leakage_models)
leakage_models_df.to_csv("outputs/leakage_model_comparison.csv", index=False)
print(leakage_models_df.to_string(index=False))

models = {"lr": plain_lr()}
for k in [3, 5, 7, 9, 11]:
    models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
for n_trees in [10, 20, 50, 100]:
    models[f"rf_{n_trees}"] = RandomForestClassifier(n_estimators=n_trees, random_state=SEED)
for learning_rate in [0.1, 0.5]:
    models[f"gb_lr{learning_rate}"] = GradientBoostingClassifier(
        learning_rate=learning_rate, max_depth=3, n_estimators=100, random_state=SEED
    )

model_comparison = []
for name, model in models.items():
    scores = cross_validate(
        make_model(model), X_train, y_train, cv=cv,
        scoring=["f1", "roc_auc", "accuracy"], return_train_score=True,
    )
    auc_mean = scores["test_roc_auc"].mean()
    auc_std = scores["test_roc_auc"].std(ddof=1)

    model_comparison.append({
        "model": name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean(),
    })

model_comparison_df = pd.DataFrame(model_comparison).round(4)
model_comparison_df.to_csv("outputs/model_comparison.csv", index=False)
print(model_comparison_df[["model", "cv_f1_mean", "cv_auc_mean", "cv_accuracy_mean", "train_accuracy_mean"]].to_string(index=False))

imputer = SimpleImputer(strategy="median").fit(X_train)
scaler = StandardScaler().fit(imputer.transform(X_train))
train_scaled = scaler.transform(imputer.transform(X_train))
test_scaled = scaler.transform(imputer.transform(X_test))

lr_none = plain_lr().fit(train_scaled, y_train)
lr_balanced = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(train_scaled, y_train)

smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
lr_smote = plain_lr().fit(smote_X, smote_y)

imbalance = []
for strategy, model in [("none", lr_none), ("class_weight_balanced", lr_balanced), ("smote", lr_smote)]:
    probability = model.predict_proba(test_scaled)[:, 1]
    imbalance.append({"strategy": strategy, **score_predictions(y_test, probability)})

imbalance_df = pd.DataFrame(imbalance).round(4)
imbalance_df.to_csv("outputs/imbalance_comparison.csv", index=False)
print(imbalance_df.to_string(index=False))

split_info["smote_train_rows"] = int(len(smote_y))
split_info["smote_train_churners"] = int(np.sum(smote_y))
with open("outputs/split_and_baseline.json", "w") as split_file:
    json.dump(split_info, split_file, indent=2)
print(json.dumps(split_info, indent=2))

lr_model = make_model(plain_lr()).fit(X_train, y_train)
test_probability = lr_model.predict_proba(X_test)[:, 1]

threshold_df = make_threshold_table(test_probability, y_test.to_numpy(), CONTACT_COST)
threshold_df.to_csv("outputs/threshold_table.csv", index=False)
print(threshold_df.to_string(index=False))

best_row = threshold_df.loc[threshold_df["net_value_inr"].idxmax()]
best_f1_row = threshold_df.loc[threshold_df["f1"].idxmax()]
chosen = {
    "threshold": float(best_row["threshold"]),
    "net_value_inr": float(best_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
}
with open("outputs/chosen_threshold.json", "w") as chosen_file:
    json.dump(chosen, chosen_file, indent=2)
print(json.dumps(chosen, indent=2))

doubled_df = make_threshold_table(test_probability, y_test.to_numpy(), 2 * CONTACT_COST)
best_doubled = doubled_df.loc[doubled_df["net_value_inr"].idxmax()]
print(f"contact cost INR 1,000 -> best threshold {best_doubled['threshold']:.2f}, net value INR {best_doubled['net_value_inr']:.0f}")

coefficients_df = pd.DataFrame({"feature": X.columns, "coefficient": np.round(lr_model[-1].coef_[0], 4)})
coefficients_df.to_csv("outputs/lr_coefficients.csv", index=False)
print(coefficients_df.to_string(index=False))

oof_probability = cross_val_predict(make_model(plain_lr()), X, y, cv=cv, method="predict_proba")[:, 1]
threshold = chosen["threshold"]

scores_df = pd.DataFrame({
    "subscriber_id": features_df["subscriber_id"],
    "churn_probability": np.round(oof_probability, 4),
})
scores_df["risk_band"] = "Low"
scores_df.loc[scores_df["churn_probability"] >= threshold / 2, "risk_band"] = "Medium"
scores_df.loc[scores_df["churn_probability"] >= threshold, "risk_band"] = "High"
scores_df.to_csv("outputs/churn_scores.csv", index=False)

rows_per_band = {}
churn_rate_per_band = {}
for band in ["High", "Medium", "Low"]:
    in_band = scores_df["risk_band"] == band
    rows_per_band[band] = int(in_band.sum())
    churn_rate_per_band[band] = round(float(y[in_band].mean()), 4)

summary = {
    "oof_roc_auc": round(float(roc_auc_score(y, oof_probability)), 4),
    "threshold": threshold,
    "rows_per_band": rows_per_band,
    "churn_rate_per_band": churn_rate_per_band,
}
with open("outputs/churn_scores_summary.json", "w") as summary_file:
    json.dump(summary, summary_file, indent=2)
print(json.dumps(summary, indent=2))
