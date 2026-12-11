from pathlib import Path
import shutil
import pandas as pd
from PIL import Image
import imagehash
from tqdm import tqdm

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed/unified")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Mapeo flexible para unificar nombres de carpetas de los 3 datasets
CLASS_MAP = {
    "glioma": "glioma",
    "Glioma": "glioma",
    "meningioma": "meningioma",
    "Meningioma": "meningioma",
    "pituitary": "pituitary",
    "Pituitary tumor": "pituitary",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "normal": "notumor",
    "healthy": "notumor",
    "no-tumor": "notumor",
}

def infer_class(path: Path) -> str | None:
    """Busca el nombre de la clase en las carpetas padre de la imagen."""
    for part in reversed(path.parts[:-1]):
        key = part.lower().strip().replace(" ", "_")
        if key in CLASS_MAP:
            return CLASS_MAP[key]
    return None

def prepare_dataset(hash_threshold: int = 4) -> None:
    """Unifica imágenes de data/raw y elimina duplicados visuales con pHash."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cls in set(CLASS_MAP.values()):
        (OUT_DIR / cls).mkdir(exist_ok=True)

    image_paths = [
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]

    seen_hashes: list[imagehash.ImageHash] = []
    records = []
    duplicates = 0
    skipped = 0

    for idx, img_path in enumerate(tqdm(image_paths, desc="Procesando imágenes")):
        label = infer_class(img_path)
        if label is None:
            skipped += 1
            continue

        try:
            with Image.open(img_path) as img:
                img_gray = img.convert("L")
                h = imagehash.phash(img_gray)
        except Exception:
            skipped += 1
            continue

        # Verifica si existe una imagen visualmente idéntica o casi idéntica
        if any((h - prev_h) <= hash_threshold for prev_h in seen_hashes):
            duplicates += 1
            continue

        seen_hashes.append(h)
        source = img_path.relative_to(RAW_DIR).parts[0]
        out_name = f"{label}_{source}_{idx:06d}.jpg"
        dest_path = OUT_DIR / label / out_name

        # Guarda estandarizado en JPG
        with Image.open(img_path) as img:
            img.convert("RGB").save(dest_path, "JPEG", quality=95)

        records.append({
            "filename": out_name,
            "path": str(dest_path),
            "label": label,
            "source": source,
            "phash": str(h),
        })

    df = pd.DataFrame(records)
    df.to_csv("data/processed/metadata.csv", index=False)

    print(f"\nListo:")
    print(f"  - Imágenes únicas guardadas: {len(records)}")
    print(f"  - Duplicados eliminados:     {duplicates}")
    print(f"  - Omitidas (sin clase/error): {skipped}")
    print("\nDistribución por clase:")
    print(df["label"].value_counts())

if __name__ == "__main__":
    prepare_dataset()