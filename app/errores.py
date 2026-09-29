"""Errores que el servicio le devuelve al backend.

El contrato con Spring (HttpIaClient) distingue dos familias, y esa distinción es lo que hay que respetar:

- **400, 413, 415, 422** con {"detail": "..."}: el problema es del documento. Spring le muestra ese detail al
  usuario como "Documento no procesable", así que tiene que estar en español y decir qué hacer.
- **Cualquier otra cosa** —otro 4xx, un 5xx, un timeout—: Spring lo traduce a "Servicio de IA no disponible".
"""


class DocumentoNoProcesable(Exception):
    """El documento no se puede incorporar a la base de conocimientos. El detalle lo lee el usuario."""

    def __init__(self, estado: int, detalle: str):
        assert estado in (400, 413, 415, 422), "fuera del contrato: Spring no mostraría el detalle"
        super().__init__(detalle)
        self.estado = estado
        self.detalle = detalle


class DocumentoInexistente(Exception):
    """El documento no existe en el diccionario. Es un error del backend, no del usuario."""
