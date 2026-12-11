# Recon_Tumores

Proyecto de análisis de resonancias magnéticas cerebrales con tres enfoques de Machine Learning:
1. **Clasificación:** Identificación del tipo de tumor (`glioma`, `meningioma`, `pituitary`, `notumor`).
2. **Clustering:** Agrupamiento no supervisado de imágenes/características.
3. **Regresión:** Estimación de coordenadas aproximadas $(x, y)$ del tumor.

---

## Requisitos previos

Solo necesitas tener instalado:
* **Git**
* **uv** (gestor de paquetes y entornos de Python; descarga Python 3.13 automáticamente)
* **VS Code** con la extensión oficial de Python (recomendado)

---

## Configuración inicial

### 1. Instalar `uv` (si aún no lo tienes)
Abre PowerShell y ejecuta:
```powershell
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"