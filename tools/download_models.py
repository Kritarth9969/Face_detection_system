"""Downloads and checks model files in models/.

det_500m.onnx (webcam) is downloaded automatically from the InsightFace buffalo_s package.
scrfd_2.5g_bnkps.onnx (video) is not downloaded automatically: obtain it from the
InsightFace model zoo and place it in models/. Then run `python check_setup.py`.
"""
import os
import zipfile

import requests
from tqdm import tqdm

import config

MODEL_DIR = config.MODEL_DIR
BUFFALO_S_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"


def download(url, dest):
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                     desc=os.path.basename(dest)) as bar:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.isfile(config.WEBCAM_MODEL):
        print(f"Already present: {config.WEBCAM_MODEL}")
    else:
        zip_path = os.path.join(MODEL_DIR, "buffalo_s.zip")
        download(BUFFALO_S_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extract("det_500m.onnx", MODEL_DIR)
        os.remove(zip_path)
        print(f"OK: {config.WEBCAM_MODEL}")

    if os.path.isfile(config.VIDEO_MODEL):
        print(f"Already present: {config.VIDEO_MODEL}")
    else:
        print("\nSCRFD-2.5G (scrfd_2.5g_bnkps.onnx) is not downloaded automatically.")
        print("Download it from the InsightFace model zoo and place it here:")
        print(f"  {config.VIDEO_MODEL}")

    if os.path.isfile(config.RECOGNITION_MODEL):
        print(f"Already present: {config.RECOGNITION_MODEL}")
    else:
        print("\nedgeface_xxs.onnx was not found. Place it in models/.")


if __name__ == "__main__":
    main()
