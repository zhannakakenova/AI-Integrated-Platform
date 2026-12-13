import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

from backend.analytics.datasets import FIRST_YEAR, LAST_YEAR
from backend.analytics.inference import model_artifact
from backend.analytics.titanic import FEATURES, TitanicFeatures, make_pipeline
from backend.analytics.training import train_and_save
from backend.core.config import Config
from backend.main import create_app
from frontend.views import analytics


def sample_passengers(count):
    index = np.arange(count)
    return pd.DataFrame({
        "PassengerId": index + 1,
        "Pclass": 1 + index % 3,
        "Sex": np.where(index % 2, "female", "male"),
        "Age": np.where(index % 5 == 0, np.nan, 15 + index % 55),
        "SibSp": index % 3,
        "Parch": index % 2,
        "Fare": np.where(index % 9 == 0, np.nan, 5 + index * 1.5),
        "Embarked": ["S", "C", "Q", None] * (count // 4),
        "Name": np.where(index % 2, "Example, Mrs. Alex", "Example, Mr. Alex"),
        "Cabin": None,
        "Ticket": "A",
    })


@pytest.fixture(scope="module")
def analytics_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("analytics")
    titanic = root / "datasets/titanic"
    titanic.mkdir(parents=True)
    passengers = sample_passengers(100)
    passengers["Survived"] = ((passengers.index % 2 == 1) | (passengers.index % 7 == 0)).astype(int)
    passengers.to_csv(titanic / "train.csv", index=False)
    test = sample_passengers(12).assign(PassengerId=lambda df: df.PassengerId + len(passengers))
    test.to_csv(titanic / "test.csv", index=False)
    names = root / "datasets/babynames"
    names.mkdir()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        (names / f"yob{year}.txt").write_text("Emma,F,12\nJames,M,8\n", encoding="utf-8")
    (names / f"yob{LAST_YEAR}.txt").write_text("James,M,8\n", encoding="utf-8")
    train_and_save(root)
    return root


@pytest.fixture
def api(analytics_dir, tmp_path):
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3", analytics_dir=analytics_dir))) as client:
        yield client


def test_preprocessing_fits_age_medians_on_training_only():
    fitted = sample_passengers(8).loc[:, FEATURES].assign(Pclass=2, Name="Example, Miss. Alex")
    fitted["Age"] = [10.0, 12.0, 14.0, 16.0, np.nan, np.nan, 18.0, 20.0]
    held_out = fitted.iloc[[0, 1, 2]].copy()
    held_out["Age"] = [np.nan, 100.0, np.nan]
    held_out.loc[held_out.index[2], "Name"] = None
    held_out["Embarked"] = ["Unknown", None, "Q"]
    features = TitanicFeatures().fit(fitted).transform(held_out)
    assert features.loc[held_out.index[0], "Age"] == 15.0
    assert pd.isna(features.loc[held_out.index[2], "Age"])
    pipe = make_pipeline(LogisticRegression()).fit(fitted, np.arange(len(fitted)) % 2)
    transformed = pipe[:-1].transform(held_out)
    assert np.isfinite(transformed).all()
    assert np.isfinite(pipe.predict_proba(held_out)).all()


def test_training_saves_all_six_models_results_and_unlabelled_predictions(analytics_dir):
    result = model_artifact(analytics_dir)
    rows = result["comparison"]["models"]
    assert {row["model"] for row in rows} == {
        "KNN", "Logistic Regression", "Gaussian Naive Bayes", "Decision Tree", "Random Forest", "XGBoost",
    }
    assert set(rows[0]["cv"]) == {"recall", "f1", "auroc", "average_precision"}
    assert result["selected"]["model"] == rows[0]["model"]
    assert rows[0]["cv"]["f1"] == max(row["cv"]["f1"] for row in rows)
    assert np.asarray(result["selected"]["confusion_matrix"]).sum() == 20
    assert result["methodology"]["full_training_rows"] == 100
    assert len(result["predictions"]) == 12
    assert all(0 <= row["probability"] <= 1 for row in result["predictions"])


def test_eda_routes_and_name_filtering(api):
    base = "/api/analytics/datasets"
    assert api.get(f"{base}/titanic/summary").json()["rows"] == 100
    eda = api.get(f"{base}/titanic/eda").json()
    assert sum(row["count"] for row in eda["survival"]) == 100
    assert len(eda["ages"]) == 80
    assert len(eda["correlation"]["values"]) == 6
    summary = api.get(f"{base}/babynames/summary").json()
    assert (summary["first_year"], summary["last_year"]) == (FIRST_YEAR, LAST_YEAR)
    response = api.get(f"{base}/babynames/eda", params={
        "start": LAST_YEAR - 1, "end": LAST_YEAR, "names": ["emma", "NewName"],
    })
    assert response.status_code == 200
    names = response.json()
    assert all(item["distinct_names"] == 1 for item in names["sex_totals"])
    assert names["trends"][-1] == {"name": "Emma", "sex": "F", "year": LAST_YEAR, "births": None}
    assert names["absent_names"] == ["NewName"]
    assert api.get(f"{base}/babynames/eda", params={"start": LAST_YEAR, "end": FIRST_YEAR}).status_code == 422


def test_ml_routes_validate_predict_and_preserve_phase2(api):
    base = "/api/analytics/titanic"
    assert len(api.get(f"{base}/models").json()["models"]) == 6
    assert api.get(f"{base}/model").json()["importance"]
    test = api.get(f"{base}/test-predictions").json()
    assert test["labels_available"] is False
    assert len(test["rows"]) == 12
    result = api.post(f"{base}/predict", json={"sex": "female", "passenger_class": 1})
    assert result.status_code == 200
    prediction = result.json()
    assert 0 <= prediction["probability"] <= 1
    assert prediction["survived"] == int(prediction["probability"] >= prediction["threshold"])
    assert api.post(f"{base}/predict", json={"sex": "female", "passenger_class": 4}).status_code == 422
    assert api.get("/health").status_code == 200
    assert api.get("/api/comments").json()["total"] == 0


def test_unprepared_analytics_returns_503_without_affecting_health(tmp_path):
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3", analytics_dir=tmp_path))) as client:
        assert client.get("/api/analytics/datasets/titanic/eda").status_code == 503
        assert client.get("/api/analytics/titanic/model").status_code == 503
        assert client.get("/health").status_code == 200


def test_streamlit_renders_both_eda_datasets_and_submits_prediction(api, monkeypatch):
    def call_api(method, path, *, params=None, payload=None):
        response = api.request(method, path, params=params, json=payload)
        response.raise_for_status()
        return response.json()

    monkeypatch.setattr(analytics, "request_json", call_api)
    eda = AppTest.from_string(
        'from frontend.views.analytics import render_analytics\nrender_analytics("ko", "분석")'
    ).run()
    assert not eda.exception
    assert len(eda.get("plotly_chart")) == 6
    eda.radio[0].set_value("Baby Names").run()
    assert not eda.exception
    assert len(eda.get("plotly_chart")) == 4

    comparison = AppTest.from_string(
        'from frontend.views.analytics import render_comparison, analytics_copy\n'
        'render_comparison(analytics_copy("en"))'
    ).run()
    assert not comparison.exception
    assert len(comparison.get("plotly_chart")) == 4
    assert len(comparison.dataframe[0].value) == 6

    prediction = AppTest.from_string(
        'from frontend.views.analytics import render_prediction, analytics_copy\n'
        'render_prediction(analytics_copy("en"))'
    ).run()
    prediction.button[0].click().run()
    assert not prediction.exception
    assert prediction.metric[1].label == "Estimated survival probability"
