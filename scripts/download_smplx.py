"""Download the neutral SMPL-X model from the official SMPL-X site."""

import json
import shutil
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import requests
from tqdm import tqdm

from asset_inventory import sha


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = "weights/body-models/smplx/SMPLX_NEUTRAL.npz"
ARCHIVE_MEMBER = "models/smplx/SMPLX_NEUTRAL.npz"
DOWNLOAD_URL = "https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=models_smplx_v1_1.zip"


def download_archive(path):
    email = input("SMPL-X email: ").strip()
    password = getpass("SMPL-X password: ")
    print("Signing in to SMPL-X…", flush=True)
    with requests.Session() as session:
        session.get(DOWNLOAD_URL, timeout=30).raise_for_status()
        form = {"username": email, "password": password, "commit": "Log in"}
        with session.post(DOWNLOAD_URL, data=form, stream=True, timeout=120) as response:
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise SystemExit("SMPL-X returned a web page. Check your account access at https://smpl-x.is.tue.mpg.de/download.php")
            length = response.headers.get("Content-Length", "")
            with path.open("wb") as output, tqdm(
                desc="Downloading SMPL-X", total=int(length) if length.isdigit() else None,
                unit="B", unit_scale=True, unit_divisor=1024,
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    progress.update(output.write(chunk))


def main():
    target = ROOT / MODEL_PATH
    files = json.loads((ROOT / "assets.json").read_text())["files"]
    expected_hash = next(entry["sha256"] for entry in files if entry["path"] == MODEL_PATH)
    if target.is_file() and sha(target) == expected_hash:
        print(f"Already verified: {MODEL_PATH}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp_dir:
        archive = Path(temp_dir) / "models.zip"
        download_archive(archive)
        extracted = Path(temp_dir) / target.name
        with ZipFile(archive) as models:
            if ARCHIVE_MEMBER not in models.namelist():
                raise SystemExit(f"The SMPL-X archive is missing {ARCHIVE_MEMBER}.")
            with models.open(ARCHIVE_MEMBER) as source, extracted.open("wb") as output:
                shutil.copyfileobj(source, output)
        if sha(extracted) != expected_hash:
            raise SystemExit("The neutral model checksum differs from assets.json. Check the SMPL-X archive version.")
        extracted.replace(target)
    print(f"Verified and saved {MODEL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, BadZipFile) as error:
        raise SystemExit(f"SMPL-X download failed: {error}") from None
