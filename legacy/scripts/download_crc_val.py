from pathlib import Path
import shutil
import urllib.request
import zipfile


URL = "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TEST_DIR = DATA_DIR / "CRC-VAL-HE-7K"
ZIP_PATH = DATA_DIR / "CRC-VAL-HE-7K.zip"


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.is_file():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"Extracting to {TEST_DIR}")
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(TEST_DIR)

    tif_count = sum(1 for _ in TEST_DIR.rglob("*.tif"))
    print(f"CRC-VAL-HE-7K image count: {tif_count}")
    return 0 if tif_count == 7180 else 1


if __name__ == "__main__":
    raise SystemExit(main())
