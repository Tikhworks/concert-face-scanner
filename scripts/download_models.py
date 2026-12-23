"""Cross-platform downloader for InsightFace buffalo_l ONNX models."""
from pathlib import Path
import urllib.request
import zipfile

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
REQUIRED = ("det_10g.onnx", "w600k_r50.onnx")


def main() -> None:
    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if all((models_dir / f).exists() for f in REQUIRED):
        print("Модели det_10g.onnx и w600k_r50.onnx уже скачаны.")
        return

    zip_path = models_dir / "buffalo_l.zip"
    print(f"Скачиваю {URL} ...")
    urllib.request.urlretrieve(URL, zip_path)

    print("Распаковываю det_10g.onnx и w600k_r50.onnx ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in REQUIRED:
                target = models_dir / name
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                size_mb = target.stat().st_size / (1024 * 1024)
                print(f"  OK: {target.name} ({size_mb:.1f} MB)")

    zip_path.unlink(missing_ok=True)
    print("Готово!")


if __name__ == "__main__":
    main()
