import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import StringConstraints

from backend.analytics import eda, inference
from backend.analytics.datasets import FIRST_YEAR, LAST_YEAR
from backend.schemas.analytics import PassengerInput, SurvivalPrediction

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/analytics", tags=["Data & ML"])


def analytics_root(request: Request) -> Path:
    return request.app.state.analytics_dir


Root = Annotated[Path, Depends(analytics_root)]
Dataset = Literal["titanic", "babynames"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Year = Annotated[int, Query(ge=FIRST_YEAR, le=LAST_YEAR)]


def dataset_result(function, *args) -> dict:
    try:
        return function(*args)
    except (KeyError, OSError, ValueError):
        raise HTTPException(503, "Analytics dataset is missing or could not be read") from None


def artifact(root: Root) -> dict:
    try:
        return inference.model_artifact(root)
    except Exception:
        log.warning("Titanic model artifact could not be loaded")
        raise HTTPException(503, "Titanic model is not available. Run the training command.") from None


ModelArtifact = Annotated[dict, Depends(artifact)]


@router.get("/datasets/{dataset}/summary")
def summarize(dataset: Dataset, root: Root) -> dict:
    return dataset_result(eda.dataset_summary, root / "datasets", dataset)


@router.get("/datasets/titanic/eda")
def explore_titanic(root: Root) -> dict:
    return dataset_result(eda.titanic_eda, root / "datasets")


@router.get("/datasets/babynames/eda")
def explore_baby_names(
    root: Root, start: Year = FIRST_YEAR, end: Year = LAST_YEAR,
    names: Annotated[list[Name] | None, Query(max_length=8)] = None,
) -> dict:
    if start > end:
        raise HTTPException(422, "start must be on or before end")
    return dataset_result(eda.baby_names_eda, root / "datasets", start, end, names or [])


@router.get("/titanic/models")
def compare_models(model: ModelArtifact) -> dict:
    return {**model["comparison"], "methodology": model["methodology"]}


@router.get("/titanic/model")
def selected_model(model: ModelArtifact) -> dict:
    return {**model["selected"], "methodology": model["methodology"]}


@router.get("/titanic/test-predictions")
def test_predictions(model: ModelArtifact) -> dict:
    return {"rows": model["predictions"], "labels_available": False}


@router.post("/titanic/predict")
def predict(passenger: PassengerInput, model: ModelArtifact) -> SurvivalPrediction:
    return inference.predict_passenger(model, passenger)
