"""Download the public multi-faceted EV charging transactions dataset from Figshare."""
from pathlib import Path
import json
import requests
import zipfile
import io
import sys

ARTICLE_ID = "22495141"
DATA_DIR = Path(__file__).resolve().parent / "dataset"
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Contacting the public Figshare API...")
    try:
        response = requests.get(API_URL, timeout=45)
        response.raise_for_status()
        article = response.json()
    except Exception as exc:
        print(f"Could not retrieve Figshare metadata: {exc}")
        print("You can manually download the CSV from:")
        print("https://figshare.com/articles/dataset/A_dataset_for_multi-faceted_analysis_of_electric_vehicle_charging_transactions/22495141")
        sys.exit(1)

    candidates = [
        f for f in article.get("files", [])
        if str(f.get("name", "")).lower().endswith((".csv", ".zip"))
    ]
    if not candidates:
        print("No CSV or ZIP file was listed by the Figshare API.")
        print(json.dumps(article.get("files", []), indent=2))
        print("Download the data manually from the Figshare record and place the CSV in dataset/.")
        sys.exit(1)

    # Prefer a CSV; otherwise download the first ZIP.
    candidates.sort(key=lambda f: (not f["name"].lower().endswith(".csv"), f["name"].lower()))
    selected = candidates[0]
    print(f"Downloading: {selected['name']}")
    file_response = requests.get(selected["download_url"], timeout=180)
    file_response.raise_for_status()
    content = file_response.content

    if selected["name"].lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv") and not n.endswith("/")]
            if not csv_names:
                raise RuntimeError("The downloaded ZIP did not contain a CSV file.")
            # Use the largest CSV file, which is most likely the transaction table.
            chosen = max(csv_names, key=lambda n: archive.getinfo(n).file_size)
            target = DATA_DIR / Path(chosen).name
            target.write_bytes(archive.read(chosen))
    else:
        target = DATA_DIR / Path(selected["name"]).name
        target.write_bytes(content)

    print(f"\nDataset saved to: {target}")
    print("Next run: python -m src.train_model")

if __name__ == "__main__":
    main()
