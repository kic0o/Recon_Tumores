from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from recon_tumores.config import (
    CLASS_TO_IDX,
    FEATURES_PATH,
    IMG_SIZE,
    METADATA_PATH,
    ROOT_DIR,
)


def crop_brain(gray: np.ndarray, threshold: int = 15) -> np.ndarray:
    """Recorta los bordes negros alrededor del cráneo."""
    mask = gray > threshold
    if not np.any(mask):
        return gray
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return gray[y0:y1, x0:x1]


def estimate_tumor_coords(img: np.ndarray) -> tuple[float, float]:
    """Estima el centroide (x, y) normalizado [0, 1] de la región hiperintensa."""
    h, w = img.shape
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Máscara del cerebro erosionada para evitar que el borde brillante del cráneo engañe al centroide
    brain_mask = (blurred > 15).astype(np.uint8) * 255
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    inner_mask = cv2.erode(brain_mask, kernel_erode, iterations=1)

    roi = cv2.bitwise_and(blurred, blurred, mask=inner_mask)
    valid_pixels = roi[inner_mask > 0]

    if valid_pixels.size == 0:
        return 0.5, 0.5

    # Umbral en el percentil 92 dentro del tejido cerebral
    thresh_val = float(np.percentile(valid_pixels, 92))
    _, binary = cv2.threshold(roi, thresh_val, 255, cv2.THRESH_BINARY)

    # Limpieza morfológica de ruido pequeño
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_clean, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_clean, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        m = cv2.moments(largest)
        if m["m00"] > 0:
            cx = (m["m10"] / m["m00"]) / w
            cy = (m["m01"] / m["m00"]) / h
            return float(cx), float(cy)

    # Respaldo: punto de máxima intensidad dentro de la máscara
    max_y, max_x = np.unravel_index(np.argmax(roi), roi.shape)
    return float(max_x / w), float(max_y / h)


def extract_single_image(row: dict) -> dict | None:
    """Extrae el vector de características y coordenadas para una imagen."""
    img_path = Path(row["path"])
    if not img_path.is_absolute():
        img_path = ROOT_DIR / img_path

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    cropped = crop_brain(gray)
    img = cv2.resize(cropped, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_norm = img.astype(np.float32) / 255.0

    feats: dict[str, float | int | str] = {
        "filename": row["filename"],
        "label": row["label"],
        "target": CLASS_TO_IDX[row["label"]],
    }

    # 1. Estadísticas globales de intensidad
    feats["mean"] = float(img_norm.mean())
    feats["std"] = float(img_norm.std())
    for p in (10, 25, 50, 75, 90, 95):
        feats[f"p{p}"] = float(np.percentile(img_norm, p))

    # 2. Histograma de 16 bins
    hist, _ = np.histogram(img_norm, bins=16, range=(0.0, 1.0), density=True)
    for i, val in enumerate(hist):
        feats[f"hist_{i}"] = float(val)

    # 3. Textura y bordes (Sobel y Laplaciano)
    sobel_x = cv2.Sobel(img_norm, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_norm, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)
    feats["grad_mean"] = float(grad_mag.mean())
    feats["grad_std"] = float(grad_mag.std())
    feats["laplacian_var"] = float(cv2.Laplacian(img_norm, cv2.CV_32F).var())

    # 4. Simetría hemisférica (izquierda vs derecha)
    mid = IMG_SIZE[0] // 2
    left = img_norm[:, :mid]
    right = np.fliplr(img_norm[:, mid:])
    feats["sym_abs_diff"] = float(np.abs(left - right).mean())
    feats["sym_mse"] = float(np.mean((left - right) ** 2))

    # 5. Cuadrícula espacial 4x4 (media y desviación por cuadrante)
    grid_h = IMG_SIZE[1] // 4
    grid_w = IMG_SIZE[0] // 4
    for r in range(4):
        for c in range(4):
            patch = img_norm[r * grid_h : (r + 1) * grid_h, c * grid_w : (c + 1) * grid_w]
            feats[f"grid_{r}_{c}_mean"] = float(patch.mean())
            feats[f"grid_{r}_{c}_std"] = float(patch.std())

    # 6. Coordenadas aproximadas del tumor (NaN si es 'notumor')
    if row["label"] == "notumor":
        feats["tumor_x"] = np.nan
        feats["tumor_y"] = np.nan
    else:
        cx, cy = estimate_tumor_coords(img)
        feats["tumor_x"] = cx
        feats["tumor_y"] = cy

    return feats


def build_features_dataset(max_workers: int = 8) -> None:
    """Procesa todas las imágenes de metadata.csv en paralelo y guarda features.csv."""
    df_meta = pd.read_csv(METADATA_PATH)
    rows = df_meta.to_dict(orient="records")

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for res in tqdm(
            executor.map(extract_single_image, rows),
            total=len(rows),
            desc="Extrayendo características",
        ):
            if res is not None:
                results.append(res)

    df_features = pd.DataFrame(results)
    df_features.to_csv(FEATURES_PATH, index=False)

    print(f"\nArchivo guardado en: {FEATURES_PATH}")
    print(f"Dimensiones: {df_features.shape[0]} filas x {df_features.shape[1]} columnas")


if __name__ == "__main__":
    build_features_dataset()