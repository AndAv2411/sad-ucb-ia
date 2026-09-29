"""Conversión de texto a vectores para la búsqueda por similitud."""

from typing import Protocol

from fastembed import TextEmbedding


class Embebedor(Protocol):
    dimension: int

    def embeber(self, textos: list[str]) -> list[list[float]]: ...


class EmbebedorFastembed:
    """El modelo corre en ONNX, sin PyTorch: el mismo modelo que sentence-transformers, ~2 GB menos de
    dependencias y una imagen de contenedor mucho más liviana, que en Cloud Run acorta el arranque en frío."""

    def __init__(self, modelo: str, dimension: int):
        self._modelo = TextEmbedding(model_name=modelo)
        self.dimension = dimension

    def embeber(self, textos: list[str]) -> list[list[float]]:
        vectores = [v.tolist() for v in self._modelo.embed(textos)]
        # La columna es vector(384): un modelo de otra dimensión fallaría recién al insertar, con un error
        # de base de datos que no dice nada. Se comprueba acá, donde el motivo es obvio.
        if vectores and len(vectores[0]) != self.dimension:
            raise RuntimeError(
                f"El modelo de embeddings produce vectores de {len(vectores[0])} dimensiones "
                f"y la base espera {self.dimension}."
            )
        return vectores
