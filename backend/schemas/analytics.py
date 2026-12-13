from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class PassengerInput(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    passenger_class: Literal[1, 2, 3]
    sex: Literal["female", "male"]
    age: Annotated[float, Field(ge=0, le=120)] | None = None
    siblings_spouses: Annotated[int, Field(ge=0, le=30)] = 0
    parents_children: Annotated[int, Field(ge=0, le=30)] = 0
    fare: Annotated[float, Field(ge=0, le=100000)] | None = None
    embarked: Literal["C", "Q", "S"] | None = None


class SurvivalPrediction(BaseModel):
    model: str
    survived: Literal[0, 1]
    probability: Annotated[float, Field(ge=0, le=1)]
    threshold: Annotated[float, Field(ge=0, le=1)]
