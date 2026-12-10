"""Однократная локальная подготовка библиотек переносимой модели."""
from pathlib import Path
import hashlib
import shutil
import zipfile

root = Path(__file__).resolve().parent
archive = root / "packages.zip"
target = root / "Lib" / "site-packages"
expected = "50d07b2d2f574452d0d9bf9e204258db4565274df87d535743265548533f7364"

def prepare():
    marker = root / (".ready-" + expected[:16])
    if marker.is_file() and (target / "streamlit" / "__init__.py").is_file():
        return
    print("Первый запуск. Проверяю архив библиотек…", flush=True)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Повреждён packages.zip. Распакуйте модель заново в пустую папку.")
    with zipfile.ZipFile(archive) as z:
        files = z.infolist()
        done = set()
        last = -1
        for n, item in enumerate(files):
            out = target / item.filename
            if not out.is_relative_to(target) or ".." in out.parts:
                raise ValueError(item.filename)
            if out.parent not in done:
                out.parent.mkdir(parents=True, exist_ok=True)
                done.add(out.parent)
            with z.open(item) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, 512 * 1024)
            percent = (n+1)*10//len(files)*10
            if percent != last:
                print(f"Подготовка библиотек  {percent} %", flush=True)
                last = percent
    marker.touch()
    print("Готово. При следующих запусках распаковка не потребуется.", flush=True)

if __name__ == "__main__":
    prepare()

