import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from database import DB_PATH, get_connection, init_db, upsert_image_and_features
from features import FEATURE_NAMES, extract_geometric_features, features_to_vector

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"

def load_split(split_name: str, conn):
    split_dir = RAW_DIR / split_name
    X, y = [], []
    for label_dir in sorted(split_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for img_path in sorted(label_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            feats, _ = extract_geometric_features(str(img_path))
            upsert_image_and_features(
                conn=conn,
                file_name=img_path.name,
                file_path=str(img_path.resolve()),
                split_set=split_name,
                true_label=label,
                feats=feats,
            )
            X.append(features_to_vector(feats))
            y.append(label)
    conn.commit()
    return np.array(X), np.array(y)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["dt", "rf"], default="rf")
    args = parser.parse_args()

    init_db(DB_PATH)
    with get_connection(DB_PATH) as conn:
        X_train, y_train = load_split("train", conn)
        X_test, y_test = load_split("test", conn)

    if len(X_train) == 0 or len(X_test) == 0:
        raise RuntimeError("Thiếu ảnh trong data/raw/train hoặc data/raw/test. Hãy bỏ ảnh vào trước khi huấn luyện.")

    if args.model == "dt":
        clf = DecisionTreeClassifier(max_depth=8, random_state=42)
        model_name = "DecisionTree"
    else:
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        model_name = "RandomForest"

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Model: {model_name} | Test Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))

    print("Feature Importances:")
    for name, imp in zip(FEATURE_NAMES, clf.feature_importances_):
        print(f"  - {name}: {imp:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / f"{args.model}_model.joblib"
    joblib.dump({"model": clf, "model_name": model_name, "features": FEATURE_NAMES}, out_path)
    print(f"Đã lưu mô hình tại: {out_path}")

if __name__ == "__main__":
    main()
