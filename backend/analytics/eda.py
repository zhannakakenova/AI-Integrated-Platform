from functools import lru_cache
from pathlib import Path

import pandas as pd

from backend.analytics.datasets import DATASET_URL, FIRST_YEAR, LAST_YEAR


@lru_cache(maxsize=4)
def titanic_train(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "titanic/train.csv")


@lru_cache(maxsize=2)
def baby_names(root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    years = [
        pd.read_csv(
            root / f"babynames/yob{year}.txt", header=None, names=["name", "sex", "births"],
            keep_default_na=False, dtype={"name": "string", "sex": "string", "births": "int64"},
        )
        .assign(year=year)
        for year in range(FIRST_YEAR, LAST_YEAR + 1)
    ]
    names = pd.concat(years, ignore_index=True)
    lookup = {name.casefold(): name for name in names["name"].unique()}
    return names, lookup


def dataset_summary(root: Path, dataset: str) -> dict:
    if dataset == "titanic":
        train = titanic_train(root)
        return {
            "dataset": dataset, "source": f"{DATASET_URL}/titanic", "rows": len(train),
            "columns": train.columns.tolist(), "survival_rate": float(train["Survived"].mean()),
        }

    names, _ = baby_names(root)
    popular = names.groupby("name")["births"].sum().nlargest(100).index.tolist()
    return {
        "dataset": dataset, "source": f"{DATASET_URL}/babynames", "rows": len(names),
        "births": int(names["births"].sum()), "first_year": FIRST_YEAR, "last_year": LAST_YEAR,
        "suggested_names": popular,
    }


def titanic_eda(root: Path) -> dict:
    data = titanic_train(root)
    counts = data["Survived"].value_counts().sort_index()
    by_sex = data.groupby("Sex")["Survived"].agg(["count", "sum", "mean"]).reset_index()
    by_class = data.groupby("Pclass")["Survived"].agg(["count", "sum", "mean"]).reset_index()
    analysis_columns = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    correlation = data[analysis_columns].corr(method="pearson")
    missing = data.isna().sum()
    return {
        "survival": [{"survived": int(label), "count": int(count)} for label, count in counts.items()],
        "by_sex": by_sex.rename(columns={"Sex": "sex", "sum": "survived", "mean": "rate"}).to_dict("records"),
        "by_class": by_class.rename(columns={"Pclass": "class", "sum": "survived", "mean": "rate"}).to_dict("records"),
        "ages": data.loc[data["Age"].notna(), ["Age", "Survived"]].rename(
            columns={"Age": "age", "Survived": "survived"}
        ).to_dict("records"),
        "missing": [{"column": column, "count": int(count), "rate": float(count / len(data))}
                    for column, count in missing.sort_values(ascending=False).items()],
        "correlation": {"columns": analysis_columns,
                        "values": correlation.astype(object).where(correlation.notna(), None).to_numpy().tolist()},
    }


@lru_cache(maxsize=32)
def baby_names_window(root: Path, start: int, end: int) -> dict:
    data, _ = baby_names(root)
    window = data.loc[data["year"].between(start, end)]
    top = (
        window.groupby("name", as_index=False)["births"].sum()
        .sort_values(["births", "name"], ascending=[False, True]).head(15)
    )
    return {
        "top_names": top.to_dict("records"),
        "sex_totals": window.groupby("sex", as_index=False).agg(
            births=("births", "sum"), distinct_names=("name", "nunique")
        ).to_dict("records"),
        "yearly": window.groupby(["year", "sex"], as_index=False)["births"].sum().to_dict("records"),
    }


def baby_names_eda(root: Path, start: int, end: int, requested: list[str]) -> dict:
    result = baby_names_window(root, start, end)
    if not requested:
        return {**result, "trends": [], "absent_names": []}
    data, lookup = baby_names(root)
    canonical = {lookup.get(name.casefold(), name) for name in requested}
    subset = data.loc[data["name"].isin(canonical) & data["year"].between(start, end)]
    trends = []
    for (name, sex), group in subset.groupby(["name", "sex"], sort=True):
        yearly = group.set_index("year")["births"].reindex(range(start, end + 1))
        trends.extend(
            {"name": name, "sex": sex, "year": int(year), "births": None if pd.isna(count) else int(count)}
            for year, count in yearly.items()
        )
    return {**result, "trends": trends, "absent_names": sorted(canonical.difference(subset["name"]))}
