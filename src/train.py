import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_training_frame, load_raw

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-estimators", type=int, default=50)
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--no-save", action="store_true",
                    help="log to MLflow but don't overwrite models/*.joblib")      
    args = ap.parse_args()
  

    mlflow.set_experiment("cicids2017-rf")
    with mlflow.start_run() as run:
        df = clean_training_frame(load_raw())
        X, y = df.drop(columns="Label"), df["Label"]

        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=SEED)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=0.1765, stratify=y_tmp, random_state=SEED)

        mlflow.log_params({"n_estimators": args.n_estimators, "seed": SEED,
                           "class_weight": args.class_weight,
                           "n_features": X.shape[1], "n_rows": len(df)})

        rf = RandomForestClassifier(
            n_estimators=args.n_estimators, n_jobs=-1, random_state=SEED,
            class_weight=None if args.class_weight == "none" else "balanced",
        ).fit(X_train, y_train)

        val_pred, test_pred = rf.predict(X_val), rf.predict(X_test)
        mlflow.log_metrics({
            "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
            "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
        })
        mlflow.log_text(classification_report(y_test, test_pred, digits=4),
                        "test_report.txt")
        mlflow.sklearn.log_model(
            rf,
            name="model",
            input_example=X_test.head(3).astype("float64"),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        if not args.no_save:
            Path("models").mkdir(exist_ok=True)
            joblib.dump({"model": rf, "features": list(X.columns),
                         "run_id": run.info.run_id},
                        "models/rf_cicids2017.joblib", compress=3)


if __name__ == "__main__":
    main()