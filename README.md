# Evaluación 4 — Clasificador de comentarios en producción

Servicio de inferencia para clasificar reseñas de clientes en `bueno`, `malo` o `neutro`, optimizado a partir del modelo LSTM entrenado en la Evaluación 3 (`eva03/modelo_resenas.keras`).

## Variante elegida: TFLite cuantificado (`dynamic range` — `modelo_dr.tflite`)

Según las mediciones realizadas en Google Colab (CPU Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Linux, 1 hilo de CPU):
- **Calidad (`X_test`):** 100.0 % de accuracy (`0.0 pp` respecto a la línea base; criterio: `>= 98.0 %`).
- **Velocidad:** latencia media `0.281 ms`, p95 `0.321 ms` (criterio: `<= 20.0 ms`).
- **Tamaño:** `127.74 KB` en disco (`91.78 KB` gzip), equivalente al `29.5 %` de la línea base `TFLite float32` (`433.22 KB`; criterio: `<= 216.61 KB`).

## Estructura del repositorio

- `26ML_eva04_optimizacion_medicion.ipynb`: Notebook ejecutado en Colab con la línea base, cuantificación TFLite (`dynamic range` y `float16`), poda por magnitud (50 %, 80 % y 95 %), conversión a ONNX y tabla comparativa.
- `modelo_dr.tflite`: Artefacto elegido para producción (TFLite cuantificado *dynamic range*).
- `vocabulario.json`: Vocabulario extraído de la capa `TextVectorization` del modelo original (`LARGO = 25`).
- `casos_ci.json`: Subconjunto fijo de 30 casos reales de `X_test` para verificación automática en CI.
- `app.py`: API REST con FastAPI (`GET /salud` y `POST /clasificar`) usando `ai-edge-litert` en Linux (sin TensorFlow completo) y vectorización pura en Python.
- `test_servicio.py`: Pruebas automáticas con `pytest` (salud, formato, entradas inválidas, vectorizado, accuracy mínima `>= 0.98`, latencia p95 `<= 20 ms` y tamaño `<= 216.61 KB`).
- `.github/workflows/ci.yml`: Pipeline de GitHub Actions que ejecuta `pytest -v` en cada `push` y `pull_request`.

## Ejecución local del servicio (Windows / Linux / macOS)

Requiere **Python 3.10–3.13**:

```powershell
# Windows PowerShell (usando Python 3.12):
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# En Linux/macOS:
# python3 -m venv .venv
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Con el servidor levantado también puedes probar de forma interactiva en `http://localhost:8000/docs`.

### Probar endpoints desde Windows PowerShell

*(En PowerShell usa `curl.exe` en lugar de `curl`, ya que `curl` es alias de `Invoke-WebRequest`.)*

**Healthcheck:**
```powershell
curl.exe http://localhost:8000/salud
```

**Clasificar comentarios (5 ejemplos propios de la Evaluación 3):**
```powershell
curl.exe -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"el producto no fue malo, fue excelente, una maravilla\"}"
curl.exe -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"súper bonito el diseño, pero se quemó al enchufarlo, plata botada\"}"
curl.exe -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"hace la pega, me sirve para salir del paso pero los materiales son plásticos\"}"
curl.exe -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"la mejor inversión, llegó al día siguiente e instalarlo fue facilísimo\"}"
curl.exe -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"terrible penca el servicio, venía roto y soporte técnico nunca contestó\"}"
```

**Probar rechazo de entrada inválida (HTTP 422):**
```powershell
curl.exe -i -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"\"}"
```

### Ejecutar pruebas

```powershell
pytest -v
```

### Evidenciar detección de regresión en CI

1. Haz `push` con `modelo_dr.tflite` y umbrales válidos → GitHub Actions pasa en verde.
2. Para provocar una ejecución fallida controlada y reproducible: baja temporalmente un umbral (por ejemplo `TAM_MAX_KB = 100.0` en `test_servicio.py`) o reemplaza el modelo por una versión degradada, haz `push` y captura la evidencia del fallo en GitHub Actions. Luego revierte el cambio (`git revert`) y haz `push` para dejar el repositorio en verde.
