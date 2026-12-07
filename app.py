import json
import os
import re
import threading

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter

CLASES = ['bueno', 'malo', 'neutro']  # Mismo orden alfabético de LabelEncoder en Eva 3
LARGO = 25  # output_sequence_length usado en modelo_resenas.keras

MODEL_PATH = os.getenv('MODEL_PATH', 'modelo_dr.tflite')
VOCAB_PATH = os.getenv('VOCAB_PATH', 'vocabulario.json')

with open(VOCAB_PATH, encoding='utf-8') as f:
    vocab = json.load(f)

indice = {palabra: i for i, palabra in enumerate(vocab)}  # '' = 0 (padding), '[UNK]' = 1
PUNT = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")


def vectorizar(texto: str) -> np.ndarray:
    """Replica TextVectorization(lower_and_strip_punctuation, whitespace, int, len=25) sin TensorFlow."""
    palabras = PUNT.sub('', texto.lower()).split()
    ids = [indice.get(p, 1) for p in palabras][:LARGO]
    return np.array([ids + [0] * (LARGO - len(ids))], dtype=np.int32)


interprete = Interpreter(model_path=MODEL_PATH, num_threads=1)
interprete.allocate_tensors()
INDICE_ENTRADA = interprete.get_input_details()[0]['index']
INDICE_SALIDA = interprete.get_output_details()[0]['index']
_lock = threading.Lock()


def predecir(entrada: np.ndarray) -> np.ndarray:
    with _lock:
        interprete.set_tensor(INDICE_ENTRADA, entrada)
        interprete.invoke()
        return interprete.get_tensor(INDICE_SALIDA)[0].copy()


app = FastAPI(
    title='Clasificador de comentarios',
    description='Servicio de inferencia TFLite (dynamic range) para clasificar reseñas en bueno, malo o neutro.',
    version='1.0.0',
)


class Comentario(BaseModel):
    texto: str = Field(min_length=1, max_length=1000)

    @field_validator('texto')
    @classmethod
    def no_solo_espacios(cls, v: str) -> str:
        limpio = v.strip()
        if not limpio:
            raise ValueError('El comentario no puede estar vacío ni contener solo espacios.')
        return limpio


@app.get('/salud')
def salud():
    return {'estado': 'ok'}


@app.post('/clasificar')
def clasificar(c: Comentario):
    probs = predecir(vectorizar(c.texto))
    return {
        'clase': CLASES[int(probs.argmax())],
        'probabilidades': {k: round(float(v), 4) for k, v in zip(CLASES, probs)},
    }
