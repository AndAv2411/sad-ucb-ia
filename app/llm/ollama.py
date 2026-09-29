"""Proveedor local: un modelo servido por Ollama, para la demostración sin depender de una cuenta de pago."""

import json
from typing import Any

import httpx

from app.llm import ProveedorNoDisponible


class ProveedorOllama:
    nombre = "ollama"

    def __init__(
        self,
        url: str,
        modelo: str,
        contexto: int,
        temperatura: float,
        mantener_cargado: str,
        timeout: float,
        transporte: httpx.BaseTransport | None = None,
    ):
        self.modelo = modelo
        self._contexto = contexto
        self._temperatura = temperatura
        self._mantener_cargado = mantener_cargado
        self._http = httpx.Client(base_url=url, timeout=timeout, transport=transporte)

    def generar_json(self, sistema: str, usuario: str, esquema: dict[str, Any]) -> dict[str, Any]:
        cuerpo = {
            "model": self.modelo,
            "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
            # Ollama restringe la salida a este esquema JSON. Es lo que hace confiable pedirle al modelo una
            # estructura fija (descripción, categoría, impacto, probabilidad, referencia NIA).
            "format": esquema,
            "stream": False,
            "keep_alive": self._mantener_cargado,
            "options": {"num_ctx": self._contexto, "temperature": self._temperatura},
        }
        try:
            respuesta = self._http.post("/api/chat", json=cuerpo)
            respuesta.raise_for_status()
            contenido = respuesta.json()["message"]["content"]
            resultado = json.loads(contenido)
        except httpx.HTTPError as ex:
            raise ProveedorNoDisponible(f"Ollama no respondió: {ex}") from ex
        except (KeyError, TypeError, json.JSONDecodeError) as ex:
            raise ProveedorNoDisponible("Ollama devolvió una respuesta que no es el JSON pedido") from ex
        if not isinstance(resultado, dict):
            raise ProveedorNoDisponible("Ollama devolvió JSON, pero no un objeto")
        return resultado

    def precargar(self) -> None:
        """Una petición sin prompt carga el modelo en la GPU y lo deja ahí `mantener_cargado`.

        Sin esto, la primera consulta de la demostración pagaría la carga: medida en 40 s, sobre 109 s de la
        consulta en frío, contra una mediana de 60 s en caliente (RNF-02)."""
        try:
            self._http.post(
                "/api/generate", json={"model": self.modelo, "keep_alive": self._mantener_cargado}
            ).raise_for_status()
        except httpx.HTTPError as ex:
            raise ProveedorNoDisponible(f"No se pudo precargar {self.modelo} en Ollama: {ex}") from ex

    def estado(self) -> dict[str, Any]:
        try:
            modelos = self._http.get("/api/tags", timeout=5).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return {
                "proveedor": self.nombre,
                "modelo": self.modelo,
                "disponible": False,
                "motivo": "Ollama no responde",
            }
        nombres = {m.get("name") for m in modelos}
        presente = self.modelo in nombres
        estado: dict[str, Any] = {"proveedor": self.nombre, "modelo": self.modelo, "disponible": presente}
        if not presente:
            estado["motivo"] = (
                f"Ollama responde, pero no tiene el modelo {self.modelo} (ollama pull {self.modelo})"
            )
        return estado
