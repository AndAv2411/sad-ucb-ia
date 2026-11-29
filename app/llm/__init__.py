"""El modelo de lenguaje, detrás de una interfaz: el proveedor se elige por configuración.

Hay dos: Ollama (`ollama`), un modelo local para la demostración y el piloto, y Gemini (`gemini`), en la nube,
para el despliegue final. Se elige con `SAD_UCB_IA_LLM_PROVEEDOR`; nada más del servicio cambia, y como los
embeddings no dependen del proveedor, tampoco hay que reindexar.
"""

from typing import Any, Protocol

from app.config import Configuracion


class ProveedorLlm(Protocol):
    nombre: str
    modelo: str

    def generar_json(self, sistema: str, usuario: str, esquema: dict[str, Any]) -> dict[str, Any]:
        """La respuesta del modelo como objeto JSON que cumple `esquema`."""
        ...

    def precargar(self) -> None:
        """Deja el modelo en memoria para que la primera consulta no pague la carga."""
        ...

    def estado(self) -> dict[str, Any]:
        """Si el proveedor responde y tiene el modelo, para /health."""
        ...


class ProveedorNoDisponible(Exception):
    """El modelo de lenguaje no respondió, o respondió algo que no es lo pedido."""


def crear_proveedor(config: Configuracion) -> ProveedorLlm:
    proveedor = config.llm_proveedor.strip().lower()
    if proveedor == "ollama":
        from app.llm.ollama import ProveedorOllama

        return ProveedorOllama(
            url=config.ollama_url,
            modelo=config.ollama_modelo,
            contexto=config.llm_contexto,
            temperatura=config.llm_temperatura,
            mantener_cargado=config.llm_mantener_cargado,
            timeout=config.llm_timeout_segundos,
        )
    if proveedor == "gemini":
        from app.llm.gemini import ProveedorGemini

        clave = config.gemini_clave.get_secret_value().strip()
        if not clave:
            raise ValueError("Con SAD_UCB_IA_LLM_PROVEEDOR=gemini hace falta SAD_UCB_IA_GEMINI_CLAVE.")
        return ProveedorGemini(
            url=config.gemini_url,
            modelo=config.gemini_modelo,
            clave=clave,
            temperatura=config.llm_temperatura,
            timeout=config.gemini_timeout_segundos,
            razonamiento=config.gemini_razonamiento,
            max_salida=config.gemini_max_salida,
        )
    raise ValueError(
        f"Proveedor de modelo de lenguaje no soportado: {config.llm_proveedor!r}. "
        "Existen 'ollama' y 'gemini'."
    )
