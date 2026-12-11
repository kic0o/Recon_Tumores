from pathlib import Path

# Raíz del proyecto (Recon_Tumores/)
ROOT_DIR = Path(__file__).resolve().parents[2]

# Rutas de datos
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
UNIFIED_DIR = PROCESSED_DIR / "unified"
METADATA_PATH = PROCESSED_DIR / "metadata.csv"
FEATURES_PATH = PROCESSED_DIR / "features.csv"

# Rutas de salida (se crean automáticamente si no existen)
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

for _dir in (MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Parámetros globales
IMG_SIZE = (128, 128)
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Mapeo de clases
CLASS_TO_IDX = {
    "notumor": 0,
    "glioma": 1,
    "meningioma": 2,
    "pituitary": 3,
}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}