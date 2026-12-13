import json
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, make_scorer, precision_recall_curve,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from backend.analytics.datasets import REVISION
from backend.analytics.titanic import FEATURES, make_pipeline

SEED = 42
THRESHOLD = 0.5
FOLDS = 5
VALIDATION_FRACTION = 0.2
RANKING_METRICS = ("f1", "average_precision", "auroc")


def threshold_score(labels, probability, *, metric):
    return metric(labels, probability >= THRESHOLD, zero_division=0)


SCORING = {
    "recall": make_scorer(threshold_score, response_method="predict_proba", metric=recall_score),
    "f1": make_scorer(threshold_score, response_method="predict_proba", metric=f1_score),
    "auroc": "roc_auc",
    "average_precision": "average_precision",
}


def candidates():
    return {
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 9, 15], "weights": ["uniform", "distance"]}),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=SEED),
                                {"C": [0.1, 0.5, 1.0, 5.0]}),
        "Gaussian Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [None, 3, 5, 8], "min_samples_leaf": [1, 4]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
                          {"n_estimators": [100, 200], "max_depth": [None, 5, 8], "min_samples_leaf": [1, 3]}),
        "XGBoost": (XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1),
                    {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 6]}),
    }


def metrics(labels, probability):
    predicted = probability >= THRESHOLD
    return {
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "auroc": float(roc_auc_score(labels, probability)),
        "average_precision": float(average_precision_score(labels, probability)),
    }


def curves(labels, probability):
    fpr, tpr, _ = roc_curve(labels, probability)
    precision, recall, _ = precision_recall_curve(labels, probability)
    return {"roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr": {"recall": recall.tolist(), "precision": precision.tolist()}}


def score_key(scores):
    return tuple(-scores[key] for key in RANKING_METRICS)


def best_grid_index(results):
    return min(range(len(results["params"])), key=lambda index: (
        *score_key({key: results[f"mean_test_{key}"][index] for key in RANKING_METRICS}),
        index,
    ))


def train_models(labelled: pd.DataFrame, unlabelled: pd.DataFrame) -> dict:
    if set(labelled["Survived"].unique()) != {0, 1} or "Survived" in unlabelled:
        raise ValueError("Expected binary labels in train.csv and an unlabelled test.csv")
    if not unlabelled["PassengerId"].is_unique:
        raise ValueError("test.csv contains duplicate passenger IDs")
    passengers = labelled.loc[:, FEATURES]
    labels = labelled["Survived"].astype(int)
    x_train, x_validation, y_train, y_validation = train_test_split(
        passengers, labels, test_size=VALIDATION_FRACTION, stratify=labels, random_state=SEED,
    )
    folds = list(StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(x_train, y_train))
    choices = candidates()
    comparison = []
    validation_curves = {}

    with threadpool_limits(limits=1):
        for name, (classifier, _) in choices.items():
            pipeline = make_pipeline(classifier)
            scores = cross_validate(pipeline, x_train, y_train, cv=folds, scoring=SCORING, error_score="raise")
            comparison.append({"model": name, "cv": {
                key: float(np.mean(scores[f"test_{key}"])) for key in SCORING
            }})
        comparison.sort(key=lambda row: (*score_key(row["cv"]), row["model"]))
        selected = comparison[0]["model"]
        classifier, grid = choices[selected]
        search = GridSearchCV(
            make_pipeline(classifier), {f"model__{key}": values for key, values in grid.items()},
            cv=folds, scoring=SCORING, refit=best_grid_index, error_score="raise",
        ).fit(x_train, y_train)

        # Evaluate the held-out labels only after model and hyperparameters have been fixed.
        for row in comparison:
            name = row["model"]
            baseline = make_pipeline(choices[name][0]).fit(x_train, y_train)
            probability = baseline.predict_proba(x_validation)[:, 1]
            row["validation"] = metrics(y_validation, probability)
            validation_curves[name] = curves(y_validation, probability)
        tuned = search.best_estimator_
        probability = tuned.predict_proba(x_validation)[:, 1]
        importance = permutation_importance(
            tuned, x_validation, y_validation, scoring=SCORING["f1"], n_repeats=12, random_state=SEED,
        )
        model = clone(tuned).fit(passengers, labels)
        test_probability = model.predict_proba(unlabelled.loc[:, FEATURES])[:, 1]

    selection = {
        "model": selected,
        "parameters": {key.removeprefix("model__"): value for key, value in search.best_params_.items()},
        "cv": {key: float(search.cv_results_[f"mean_test_{key}"][search.best_index_]) for key in SCORING},
        "validation": metrics(y_validation, probability),
        "curves": curves(y_validation, probability),
        "confusion_matrix": confusion_matrix(y_validation, probability >= THRESHOLD, labels=[0, 1]).tolist(),
        "importance": sorted(
            ({"feature": col, "mean": float(mean), "std": float(std)}
             for col, mean, std in zip(FEATURES, importance.importances_mean, importance.importances_std)),
            key=lambda item: -item["mean"],
        ),
    }
    return {
        "model": model,
        "comparison": {"models": comparison, "curves": validation_curves,
                       "validation_prevalence": float(y_validation.mean())},
        "selected": selection,
        "predictions": [
            {"passenger_id": int(passenger), "survived": int(p >= THRESHOLD), "probability": float(p)}
            for passenger, p in zip(unlabelled["PassengerId"], test_probability)
        ],
        "methodology": {
            "seed": SEED, "folds": FOLDS, "validation_fraction": VALIDATION_FRACTION,
            "development_rows": len(x_train), "validation_rows": len(x_validation), "full_training_rows": len(labels),
            "positive_class": 1, "threshold": THRESHOLD, "dataset_revision": REVISION,
        },
    }


def train_and_save(root: Path) -> dict:
    train_path = root / "datasets/titanic/train.csv"
    test_path = root / "datasets/titanic/test.csv"
    result = train_models(pd.read_csv(train_path), pd.read_csv(test_path))
    for path in (train_path, test_path):
        with path.open("rb") as dataset:
            result["methodology"][f"{path.stem}_sha256"] = file_digest(dataset, "sha256").hexdigest()
    destination = root / "model/titanic.joblib"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        joblib.dump(result, path, compress=3)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    from backend.core.config import Config

    artifact = train_and_save(Config.from_environment().analytics_dir)
    print(json.dumps({
        "comparison": artifact["comparison"]["models"],
        "selected": {key: artifact["selected"][key] for key in ("model", "parameters", "cv", "validation")},
        "test_predictions": len(artifact["predictions"]),
        "methodology": artifact["methodology"],
    }, indent=2))
