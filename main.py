import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import xgboost as xgb


def plot_confusion_matrix(cm, model_name, y_test):
    """Plot confusion matrix heatmap"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(feature_importance_df, top_n=15):
    """Plot top N feature importance"""
    plt.figure(figsize=(10, 6))
    top_features = feature_importance_df.head(top_n)
    plt.barh(top_features['Feature'], top_features['Importance'], color='steelblue')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.title(f'Top {top_n} Feature Importance (Random Forest)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_plot.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("Script started...")

    # Load dataset
    df = pd.read_csv("final_fraud_data.csv")

    print("\nDataset Loaded")
    print(df.head())

    target = "is_fraud"

    if target not in df.columns:
        print(f"Error: '{target}' column not found in dataset.")
        return

    # Features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Convert categorical columns if any
    X = pd.get_dummies(X, drop_first=True)

    print("\nFraud distribution:")
    print(df[target].value_counts())

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # =========================================================
    # 1. Isolation Forest
    # =========================================================
    print("\n" + "=" * 60)
    print("RUNNING ISOLATION FOREST")
    print("=" * 60)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    iso = IsolationForest(contamination=0.05, random_state=42)
    iso.fit(X_train_scaled)

    y_pred_iso = iso.predict(X_test_scaled)

    # Convert output: -1 means anomaly/fraud, 1 means normal
    y_pred_iso = np.where(y_pred_iso == -1, 1, 0)

    iso_accuracy = accuracy_score(y_test, y_pred_iso)
    iso_precision = precision_score(y_test, y_pred_iso, zero_division=0)
    iso_recall = recall_score(y_test, y_pred_iso, zero_division=0)
    iso_cm = confusion_matrix(y_test, y_pred_iso)

    print("\n" + "-" * 60)
    print("ISOLATION FOREST PERFORMANCE METRICS")
    print("-" * 60)
    print(f"Accuracy : {iso_accuracy:.4f}")
    print(f"Precision: {iso_precision:.4f}")
    print(f"Recall   : {iso_recall:.4f}")
    
    print("\n📊 Confusion Matrix:")
    print(iso_cm)
    
    plot_confusion_matrix(iso_cm, "Isolation Forest", y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_iso, zero_division=0))

    # =========================================================
    # 2. Random Forest (Tuned)
    # =========================================================
    print("\n" + "=" * 60)
    print("RUNNING TUNED RANDOM FOREST")
    print("=" * 60)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42
    )
    rf.fit(X_train, y_train)

    # Default prediction
    y_pred_rf = rf.predict(X_test)

    rf_accuracy = accuracy_score(y_test, y_pred_rf)
    rf_precision = precision_score(y_test, y_pred_rf, zero_division=0)
    rf_recall = recall_score(y_test, y_pred_rf, zero_division=0)
    rf_f1 = f1_score(y_test, y_pred_rf, zero_division=0)
    rf_cm = confusion_matrix(y_test, y_pred_rf)

    print("\n" + "-" * 60)
    print("RANDOM FOREST PERFORMANCE METRICS (Default Threshold)")
    print("-" * 60)
    print(f"Accuracy : {rf_accuracy:.4f}")
    print(f"Precision: {rf_precision:.4f}")
    print(f"Recall   : {rf_recall:.4f}")
    print(f"F1-Score : {rf_f1:.4f}")

    print("\n📊 Confusion Matrix:")
    print(rf_cm)
    
    plot_confusion_matrix(rf_cm, "Random Forest Default", y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf, zero_division=0))

    # Threshold tuning
    y_prob_rf = rf.predict_proba(X_test)[:, 1]
    
    # Try threshold 0.3
    y_pred_rf_03 = (y_prob_rf > 0.3).astype(int)
    rf_accuracy_03 = accuracy_score(y_test, y_pred_rf_03)
    rf_precision_03 = precision_score(y_test, y_pred_rf_03, zero_division=0)
    rf_recall_03 = recall_score(y_test, y_pred_rf_03, zero_division=0)
    rf_f1_03 = f1_score(y_test, y_pred_rf_03, zero_division=0)
    rf_cm_03 = confusion_matrix(y_test, y_pred_rf_03)

    print("\n" + "-" * 60)
    print("RANDOM FOREST PERFORMANCE METRICS (Threshold 0.3)")
    print("-" * 60)
    print(f"Accuracy : {rf_accuracy_03:.4f}")
    print(f"Precision: {rf_precision_03:.4f}")
    print(f"Recall   : {rf_recall_03:.4f}")
    print(f"F1-Score : {rf_f1_03:.4f}")

    print("\n📊 Confusion Matrix:")
    print(rf_cm_03)
    
    plot_confusion_matrix(rf_cm_03, "Random Forest Threshold 0.3", y_test)

    # Try threshold 0.4
    y_pred_rf_04 = (y_prob_rf > 0.4).astype(int)
    rf_accuracy_04 = accuracy_score(y_test, y_pred_rf_04)
    rf_precision_04 = precision_score(y_test, y_pred_rf_04, zero_division=0)
    rf_recall_04 = recall_score(y_test, y_pred_rf_04, zero_division=0)
    rf_f1_04 = f1_score(y_test, y_pred_rf_04, zero_division=0)
    rf_cm_04 = confusion_matrix(y_test, y_pred_rf_04)

    print("\n" + "-" * 60)
    print("RANDOM FOREST PERFORMANCE METRICS (Threshold 0.4)")
    print("-" * 60)
    print(f"Accuracy : {rf_accuracy_04:.4f}")
    print(f"Precision: {rf_precision_04:.4f}")
    print(f"Recall   : {rf_recall_04:.4f}")
    print(f"F1-Score : {rf_f1_04:.4f}")

    print("\n📊 Confusion Matrix:")
    print(rf_cm_04)
    
    plot_confusion_matrix(rf_cm_04, "Random Forest Threshold 0.4", y_test)

    # ROC-AUC
    auc_rf = roc_auc_score(y_test, y_prob_rf)
    print(f"\nROC-AUC: {auc_rf:.4f}")
    print("ROC-AUC gives overall model performance independent of threshold.")

    # =========================================================
    # 2.5. Random Forest with SMOTE
    # =========================================================
    print("\n" + "=" * 60)
    print("RUNNING RANDOM FOREST WITH SMOTE")
    print("=" * 60)

    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    print(f"Original training set: {X_train.shape[0]} samples")
    print(f"SMOTE training set: {X_train_sm.shape[0]} samples")
    print(f"Fraud distribution after SMOTE: {y_train_sm.value_counts()}")

    rf_sm = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    )
    rf_sm.fit(X_train_sm, y_train_sm)

    y_pred_rf_sm = rf_sm.predict(X_test)

    rf_sm_accuracy = accuracy_score(y_test, y_pred_rf_sm)
    rf_sm_precision = precision_score(y_test, y_pred_rf_sm, zero_division=0)
    rf_sm_recall = recall_score(y_test, y_pred_rf_sm, zero_division=0)
    rf_sm_f1 = f1_score(y_test, y_pred_rf_sm, zero_division=0)
    rf_sm_cm = confusion_matrix(y_test, y_pred_rf_sm)

    print("\n" + "-" * 60)
    print("RANDOM FOREST WITH SMOTE PERFORMANCE METRICS")
    print("-" * 60)
    print(f"Accuracy : {rf_sm_accuracy:.4f}")
    print(f"Precision: {rf_sm_precision:.4f}")
    print(f"Recall   : {rf_sm_recall:.4f}")
    print(f"F1-Score : {rf_sm_f1:.4f}")

    print("\n📊 Confusion Matrix:")
    print(rf_sm_cm)
    
    plot_confusion_matrix(rf_sm_cm, "Random Forest SMOTE", y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf_sm, zero_division=0))

    y_prob_rf_sm = rf_sm.predict_proba(X_test)[:, 1]
    auc_rf_sm = roc_auc_score(y_test, y_prob_rf_sm)
    print(f"\nROC-AUC: {auc_rf_sm:.4f}")
    print("SMOTE helps balance the dataset and improves fraud detection.")

    # =========================================================
    # 2.6. Logistic Regression
    # =========================================================
    print("\n" + "=" * 60)
    print("RUNNING LOGISTIC REGRESSION")
    print("=" * 60)

    lr = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)

    lr_accuracy = accuracy_score(y_test, y_pred_lr)
    lr_precision = precision_score(y_test, y_pred_lr, zero_division=0)
    lr_recall = recall_score(y_test, y_pred_lr, zero_division=0)
    lr_f1 = f1_score(y_test, y_pred_lr, zero_division=0)
    lr_cm = confusion_matrix(y_test, y_pred_lr)

    print("\n" + "-" * 60)
    print("LOGISTIC REGRESSION PERFORMANCE METRICS")
    print("-" * 60)
    print(f"Accuracy : {lr_accuracy:.4f}")
    print(f"Precision: {lr_precision:.4f}")
    print(f"Recall   : {lr_recall:.4f}")
    print(f"F1-Score : {lr_f1:.4f}")

    print("\n📊 Confusion Matrix:")
    print(lr_cm)
    
    plot_confusion_matrix(lr_cm, "Logistic Regression", y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_lr, zero_division=0))

    y_prob_lr = lr.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, y_prob_lr)
    print(f"\nROC-AUC: {auc_lr:.4f}")

    # =========================================================
    # 2.7. XGBoost
    # =========================================================
    print("\n" + "=" * 60)
    print("RUNNING XGBOOST")
    print("=" * 60)

    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),  # for imbalance
        random_state=42
    )
    xgb_model.fit(X_train, y_train)

    y_pred_xgb = xgb_model.predict(X_test)

    xgb_accuracy = accuracy_score(y_test, y_pred_xgb)
    xgb_precision = precision_score(y_test, y_pred_xgb, zero_division=0)
    xgb_recall = recall_score(y_test, y_pred_xgb, zero_division=0)
    xgb_f1 = f1_score(y_test, y_pred_xgb, zero_division=0)
    xgb_cm = confusion_matrix(y_test, y_pred_xgb)

    print("\n" + "-" * 60)
    print("XGBOOST PERFORMANCE METRICS")
    print("-" * 60)
    print(f"Accuracy : {xgb_accuracy:.4f}")
    print(f"Precision: {xgb_precision:.4f}")
    print(f"Recall   : {xgb_recall:.4f}")
    print(f"F1-Score : {xgb_f1:.4f}")

    print("\n📊 Confusion Matrix:")
    print(xgb_cm)
    
    plot_confusion_matrix(xgb_cm, "XGBoost", y_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_xgb, zero_division=0))

    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
    auc_xgb = roc_auc_score(y_test, y_prob_xgb)
    print(f"\nROC-AUC: {auc_xgb:.4f}")

    # =========================================================
    # 3. Feature Importance for Random Forest
    # =========================================================
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (RANDOM FOREST)")
    print("=" * 60)

    feature_importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\n📈 Top 15 Features by Importance:")
    print(feature_importance_df.head(15))

    # Save and visualize feature importance
    feature_importance_df.to_csv("feature_importance.csv", index=False)
    print("\n✓ Feature importance saved to 'feature_importance.csv'")
    
    plot_feature_importance(feature_importance_df, top_n=15)

    # =========================================================
    # 4. Feature Importance Graph (Alternative Visualization)
    # =========================================================
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE GRAPH")
    print("=" * 60)

    importance = rf.feature_importances_
    features = X.columns

    feat_imp = pd.Series(importance, index=features)
    feat_imp.sort_values().plot(kind='barh', figsize=(10, 8))
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.title('Feature Importance - Random Forest')
    plt.tight_layout()
    plt.savefig('feature_importance_graph.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Feature importance graph saved to 'feature_importance_graph.png'")


if __name__ == "__main__":
    main()