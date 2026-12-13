import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Name"]
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked", "Title"]
TITLES = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
          "Mme": "Mrs", "Mlle": "Miss", "Ms": "Miss"}


class TitanicFeatures(TransformerMixin, BaseEstimator):
    """Extract titles and learn age medians by passenger class and title inside each fold."""

    @staticmethod
    def extract(passengers: pd.DataFrame) -> pd.DataFrame:
        features = passengers.loc[:, FEATURES].copy()
        title = features.pop("Name").astype("string").str.extract(r",\s*([A-Za-z]+)\.", expand=False)
        features["Title"] = title.map(TITLES).fillna("Rare")
        for column in ["Sex", "Embarked"]:
            features[column] = features[column].astype(object).fillna(np.nan)
        for column in NUMERIC:
            features[column] = pd.to_numeric(features[column], errors="coerce").astype(float)
        return features

    def fit(self, passengers, y=None):
        features = self.extract(passengers)
        self.age_medians_ = features.groupby(["Pclass", "Title"])["Age"].median()
        return self

    def transform(self, passengers):
        features = self.extract(passengers)
        groups = pd.MultiIndex.from_frame(features[["Pclass", "Title"]])
        group_age = pd.Series(self.age_medians_.reindex(groups).to_numpy(), index=features.index)
        features["Age"] = features["Age"].fillna(group_age)
        return features


def make_pipeline(classifier) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    return Pipeline([("features", TitanicFeatures()), ("preprocess", preprocessing), ("model", classifier)])
