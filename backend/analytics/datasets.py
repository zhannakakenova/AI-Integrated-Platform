from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "a892791ce5a3831134cfa2989033ecbb9289f1ea"
DATASET_URL = f"https://github.com/wesm/pydata-book/tree/{REVISION}/datasets"
RAW_URL = f"https://raw.githubusercontent.com/wesm/pydata-book/{REVISION}/datasets"
FIRST_YEAR = 1880
LAST_YEAR = 2010


def download_file(root: Path, relative_path: str) -> None:
    target = root / relative_path
    if target.is_file() and target.stat().st_size:
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{RAW_URL}/{relative_path}", timeout=30) as response:
        content = response.read()
    if not content.strip():
        raise ValueError(f"Empty download: {relative_path}")

    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        path.write_bytes(content)
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


def download_datasets(root: Path) -> None:
    files = ["titanic/train.csv", "titanic/test.csv"]
    files.extend(f"babynames/yob{year}.txt" for year in range(FIRST_YEAR, LAST_YEAR + 1))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda file: download_file(root, file), files):
            pass


if __name__ == "__main__":
    from backend.core.config import Config

    downloads = Config.from_environment().analytics_dir / "datasets"
    download_datasets(downloads)
    print(f"Titanic and Baby Names ({FIRST_YEAR}–{LAST_YEAR}) ready at {downloads}")
