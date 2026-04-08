import os
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

# -------------------
# PATHS
# -------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAD_CSV = os.path.join(ROOT, "data", "radiomics_features.csv")
CNN_CSV = os.path.join(ROOT, "data", "cnn_features.csv")
LABELS_CSV = os.path.join(ROOT, "data", "labels.csv")

# -------------------
# Load and merge
# -------------------
def load_and_merge():
    # Load features
    df_rad = pd.read_csv(RAD_CSV)
    df_cnn = pd.read_csv(CNN_CSV)

    # Load labels (your CSV has no header, so we force column names)
    df_lbl = pd.read_csv(LABELS_CSV, header=None, names=["case_id", "malignant"])

    # Merge on case_id
    df = df_rad.merge(df_cnn, on="case_id", how="inner")
    df = df.merge(df_lbl, on="case_id", how="inner")

    # Debug: check dataset sizes
    print(f"[INFO] Radiomics features: {df_rad.shape[0]} patients")
    print(f"[INFO] CNN features: {df_cnn.shape[0]} patients")
    print(f"[INFO] Labels: {df_lbl.shape[0]} patients")
    print(f"[INFO] After merge: {df.shape[0]} patients, {df.shape[1]} columns")

    # Split X, y
    X = df.drop(columns=["case_id", "malignant"])
    y = df["malignant"].astype(int)
    return X, y

# -------------------
# Train and evaluate
# -------------------
def run_models(X, y):
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "ANN": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, random_state=42)
    }

    for name, model in models.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", model)
        ])

        # Cross-validation accuracy
        scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
        print(f"\n{name} Results:")
        print(f"  CV Mean Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

        # Train/test split for detailed report
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        print("  Classification Report:")
        print(classification_report(y_test, y_pred, digits=4))

# -------------------
# Main
# -------------------
def main():
    X, y = load_and_merge()
    run_models(X, y)

if __name__ == "__main__":
    main()
