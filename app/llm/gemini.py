"""Proveedor en la nube: Gemini, por la API REST de Google AI (generativelanguage.googleapis.com).

Es el del despliegue final (Cloud Run): no necesita GPU y responde en segundos, contra el minuto del modelo
local. Lo que se le manda ya viene enmascarado por el backend (`Enmascarador`): el nombre del cliente y de las
personas no salen de la universidad. La clave va en la cabecera `x-goog-api-key`, nunca en la URL, para que no
aparezca en los mensajes de error ni en los logs.
"""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from app.llm import ProveedorNoDisponible

log = logging.getLogger("sad_ucb_ia")

# Reintentos ante una falla pasajera (revisión del 2026-11-29). El 26/11 la primera consulta del día dio 503
# «high demand», y reintentar a mano a los pocos segundos funcionaba. Se reintenta ante un 5xx o una conexión
# que no llegó a abrirse; nunca ante un 4xx (un 429 es la cuota agotada: reintentar solo gasta más) ni ante un
# timeout de lectura (la consulta pudo haberse procesado, y esperarla de nuevo duplica la demora).
REINTENTABLES = {500, 502, 503, 504}
ESPERAS_ENTRE_INTENTOS = (2.0, 5.0)


class ProveedorGemini:
    nombre = "gemini"

    def __init__(
        self,
        url: str,
        modelo: str,
        clave: str,
        temperatura: float,
        timeout: float,
        transporte: httpx.BaseTransport | None = None,
        razonamiento: str = "",
        max_salida: int = 0,
        esperar: Callable[[float], Any] = time.sleep,
    ):
        self.modelo = modelo
        self._esperar = esperar
        self._temperatura = temperatura
        # Nivel de razonamiento de los Gemini 3.x («minimal», «low», «medium», «high»); vacío, el del modelo.
        # Flash-Lite viene en «minimal», pensado para extraer datos; sugerir riesgos y procedimientos pide
        # un poco más.
        self._razonamiento = razonamiento.strip().lower()
        self._max_salida = max_salida
        self._http = httpx.Client(
            base_url=url.rstrip("/"),
            timeout=timeout,
            transport=transporte,
            headers={"x-goog-api-key": clave},
        )

    def generar_json(self, sistema: str, usuario: str, esquema: dict[str, Any]) -> dict[str, Any]:
        cuerpo = {
            "systemInstruction": {"parts": [{"text": sistema}]},
            "contents": [{"role": "user", "parts": [{"text": usuario}]}],
            "generationConfig": {
                "temperature": self._temperatura,
                # La salida restringida a este esquema JSON, como el `format` de Ollama: la misma garantía de
                # forma, así que `depurar` y el resto del servicio no cambian.
                "responseMimeType": "application/json",
                "responseJsonSchema": esquema,
            },
        }
        if self._max_salida > 0:
            cuerpo["generationConfig"]["maxOutputTokens"] = self._max_salida
        if self._razonamiento:
            cuerpo["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self._razonamiento}
        respuesta = self._pedir(cuerpo)
        try:
            datos = respuesta.json()
        except ValueError as ex:
            raise ProveedorNoDisponible("Gemini devolvió una respuesta que no es JSON") from ex

        bloqueo = (datos.get("promptFeedback") or {}).get("blockReason")
        if bloqueo:
            raise ProveedorNoDisponible(f"Gemini rechazó la consulta ({bloqueo})")
        candidatos = datos.get("candidates") or []
        if not candidatos:
            raise ProveedorNoDisponible("Gemini no devolvió ninguna respuesta")
        candidato = candidatos[0]
        # Una respuesta cortada (MAX_TOKENS) o filtrada (SAFETY) puede traer JSON a medias: mejor decirlo que
        # devolver media lista de sugerencias como si fuera todo.
        fin = candidato.get("finishReason")
        if fin not in (None, "STOP"):
            raise ProveedorNoDisponible(f"Gemini no terminó la respuesta ({fin})")
        self._registrar_tokens(datos)
        try:
            texto = "".join(p.get("text", "") for p in candidato["content"]["parts"] if not p.get("thought"))
            resultado = json.loads(texto)
        except (KeyError, TypeError, json.JSONDecodeError) as ex:
            raise ProveedorNoDisponible("Gemini devolvió una respuesta que no es el JSON pedido") from ex
        if not isinstance(resultado, dict):
            raise ProveedorNoDisponible("Gemini devolvió JSON, pero no un objeto")
        return resultado

    def _pedir(self, cuerpo: dict[str, Any]) -> httpx.Response:
        """La llamada a la API, con hasta dos reintentos ante una falla pasajera (ver REINTENTABLES)."""
        ruta = f"/models/{self.modelo}:generateContent"
        for intento in range(len(ESPERAS_ENTRE_INTENTOS) + 1):
            ultimo = intento == len(ESPERAS_ENTRE_INTENTOS)
            try:
                respuesta = self._http.post(ruta, json=cuerpo)
            except httpx.ConnectError as ex:
                if ultimo:
                    raise ProveedorNoDisponible(f"Gemini no respondió: {ex}") from ex
                log.warning("Gemini: no se pudo conectar (%s); reintento %s", ex, intento + 1)
            except httpx.HTTPError as ex:
                raise ProveedorNoDisponible(f"Gemini no respondió: {ex}") from ex
            else:
                if respuesta.status_code == 200:
                    return respuesta
                motivo = f"Gemini respondió {respuesta.status_code}: {_motivo(respuesta)}"
                if respuesta.status_code == 429:
                    raise ProveedorNoDisponible(f"{motivo} (cuota agotada)")
                if respuesta.status_code not in REINTENTABLES or ultimo:
                    raise ProveedorNoDisponible(motivo)
                log.warning("%s; reintento %s", motivo, intento + 1)
            self._esperar(ESPERAS_ENTRE_INTENTOS[intento])
        raise AssertionError("inalcanzable")  # el último intento siempre devuelve o lanza

    def _registrar_tokens(self, datos: dict[str, Any]) -> None:
        uso = datos.get("usageMetadata") or {}
        if isinstance(uso.get("promptTokenCount"), int):
            # El razonamiento se cobra como salida: se anota aparte para saber cuánto pesa en el costo.
            log.info(
                "Gemini: %s tokens de entrada, %s de salida y %s de razonamiento",
                uso.get("promptTokenCount"),
                uso.get("candidatesTokenCount"),
                uso.get("thoughtsTokenCount", 0),
            )

    def precargar(self) -> None:
        """En la nube no hay nada que cargar: el modelo ya está servido."""

    def estado(self) -> dict[str, Any]:
        estado: dict[str, Any] = {"proveedor": self.nombre, "modelo": self.modelo}
        try:
            respuesta = self._http.get(f"/models/{self.modelo}", timeout=5)
        except httpx.HTTPError:
            return estado | {"disponible": False, "motivo": "Gemini no responde (¿hay salida a internet?)"}
        if respuesta.status_code == 200:
            return estado | {"disponible": True}
        if respuesta.status_code == 404:
            motivo = f"Gemini no tiene el modelo {self.modelo}"
        elif respuesta.status_code in (400, 401, 403):
            motivo = "Gemini rechazó la clave (SAD_UCB_IA_GEMINI_CLAVE)"
        else:
            motivo = f"Gemini respondió {respuesta.status_code}"
        return estado | {"disponible": False, "motivo": motivo}


def _motivo(respuesta: httpx.Response) -> str:
    """El mensaje de error de Google, si vino; si no, el texto recortado."""
    try:
        return str(respuesta.json()["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        return respuesta.text[:300]
