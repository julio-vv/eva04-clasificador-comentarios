import json
import os
import time

import numpy as np
from fastapi.testclient import TestClient

from app import LARGO, MODEL_PATH, app, vectorizar

cliente = TestClient(app)

# Umbrales justificados frente a los criterios de aceptación:
# - Calidad: caída <= 2 pp respecto a la base (100 %) -> >= 0.98
# - Velocidad: latencia p95 <= 20 ms por comentario en 1 hilo de CPU
# - Recursos: <= 50 % del tamaño de TFLite float32 (433.22 KB) -> <= 216.61 KB
ACC_MIN = 0.98
LAT_P95_MAX_MS = 20.0
TAM_MAX_KB = 100.0  # Umbral bajado temporalmente para provocar fallo en CI

if os.path.exists('casos_ci.json'):
    with open('casos_ci.json', encoding='utf-8') as f:
        CASOS = [tuple(par) for par in json.load(f)]
else:
    CASOS = [
        ('el producto funciona excelente y llegó antes de lo esperado', 'bueno'),
        ('pésima calidad, el equipo dejó de funcionar a los dos días', 'malo'),
        ('cumple su función, nada extraordinario pero tampoco malo', 'neutro'),
    ]


def pedir(texto: str):
    resp = cliente.post('/clasificar', json={'texto': texto})
    assert resp.status_code == 200
    return resp.json()


def test_salud():
    resp = cliente.get('/salud')
    assert resp.status_code == 200
    assert resp.json() == {'estado': 'ok'}


def test_formato():
    r = pedir('excelente producto, llegó rápido')
    assert r['clase'] in ('bueno', 'malo', 'neutro')
    assert set(r['probabilidades'].keys()) == {'bueno', 'malo', 'neutro'}
    assert abs(sum(r['probabilidades'].values()) - 1.0) < 1e-2


def test_entradas_invalidas_son_rechazadas():
    assert cliente.post('/clasificar', json={'texto': ''}).status_code == 422
    assert cliente.post('/clasificar', json={'texto': '   '}).status_code == 422
    assert cliente.post('/clasificar', json={}).status_code == 422


def test_vectorizado_tildes_y_puntuacion():
    vec = vectorizar('¡Excelente producto! Súper rápido, llegó al día siguiente.')
    assert vec.shape == (1, LARGO)
    assert vec.dtype == np.int32
    assert (vec[0] > 1).any()


def test_accuracy_minima():
    aciertos = [pedir(texto)['clase'] == etiqueta for texto, etiqueta in CASOS]
    assert np.mean(aciertos) >= ACC_MIN


def test_latencia_p95():
    for _ in range(10):
        pedir('producto regular, cumple lo básico')
    tiempos = []
    for _ in range(100):
        t0 = time.perf_counter()
        pedir('producto regular, cumple lo básico')
        tiempos.append((time.perf_counter() - t0) * 1000.0)
    assert np.percentile(tiempos, 95) <= LAT_P95_MAX_MS


def test_tamano_modelo():
    tam_kb = os.path.getsize(MODEL_PATH) / 1024.0
    assert tam_kb <= TAM_MAX_KB
