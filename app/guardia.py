"""La puerta del servicio (revisión del 2026-11-29, hallazgos #1 y #13), antes de que FastAPI lea nada.

- **Token compartido con el backend** (#1). Con `SAD_UCB_IA_TOKEN` configurado, toda petición salvo
  `/health` tiene que traer `Authorization: Bearer <token>`; si no, 401. Sin token configurado no se exige
  nada (desarrollo local, con el servicio escuchando solo en 127.0.0.1), y `crear_app` lo avisa al arrancar.
- **Tope del cuerpo** (#13). FastAPI no pone ninguno: un JSON de 2 GB se leía entero en memoria antes de que
  Pydantic validara los largos. Se corta con 413 por el `Content-Length` declarado y, si no viene (envío por
  partes), al pasarse mientras se lee.

Es middleware ASGI puro y no `@app.middleware("http")`: ese envoltorio de Starlette no deja cortar la
lectura del cuerpo a medio camino.
"""

import hmac
import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Mensaje = MutableMapping[str, Any]
Recibir = Callable[[], Awaitable[Mensaje]]
Enviar = Callable[[Mensaje], Awaitable[None]]
AppAsgi = Callable[[Mensaje, Recibir, Enviar], Awaitable[None]]

# Lo único abierto: el chequeo de salud. No toca la base ni el modelo, y lo usan el backend (estado del
# sistema) y la plataforma para saber si el servicio está vivo.
RUTAS_ABIERTAS = frozenset({"/health"})


class CuerpoDemasiadoGrande(Exception):
    pass


class Guardia:
    def __init__(self, app: AppAsgi, *, token: str, max_cuerpo_bytes: int) -> None:
        self.app = app
        self.token = token.encode()
        self.max_cuerpo_bytes = max_cuerpo_bytes

    async def __call__(self, scope: Mensaje, receive: Recibir, send: Enviar) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        cabeceras = dict(scope.get("headers") or [])

        if self.token and scope.get("path") not in RUTAS_ABIERTAS and not self._autorizado(cabeceras):
            await _responder(send, 401, "Falta el token del servicio o no es el correcto.")
            return

        declarado = cabeceras.get(b"content-length")
        if declarado is not None:
            try:
                largo = int(declarado)
            except ValueError:
                await _responder(send, 400, "Content-Length inválido.")
                return
            if largo > self.max_cuerpo_bytes:
                await _responder(send, 413, self._mensaje_413())
                return

        leidos = 0
        excedido = False
        respondida = False  # ya salió un comienzo de respuesta, de la app o el 413
        reemplazada = False  # la respuesta de la app se cambió por el 413

        async def recibir_con_tope() -> Mensaje:
            nonlocal leidos, excedido
            mensaje = await receive()
            if mensaje["type"] == "http.request":
                leidos += len(mensaje.get("body", b""))
                if leidos > self.max_cuerpo_bytes:
                    excedido = True
                    raise CuerpoDemasiadoGrande
            return mensaje

        async def enviar(mensaje: Mensaje) -> None:
            # FastAPI atrapa el error de lectura y responde 400 «error parsing the body»: si fue por el tope,
            # esa respuesta se cambia por el 413 y lo que la app siga mandando se descarta.
            nonlocal respondida, reemplazada
            if excedido and not respondida:
                respondida = reemplazada = True
                await _responder(send, 413, self._mensaje_413())
                return
            if reemplazada:
                return
            respondida = respondida or mensaje["type"] == "http.response.start"
            await send(mensaje)

        try:
            await self.app(scope, recibir_con_tope, enviar)
        except CuerpoDemasiadoGrande:
            if respondida:
                return
            await _responder(send, 413, self._mensaje_413())

    def _autorizado(self, cabeceras: dict[bytes, bytes]) -> bool:
        valor = cabeceras.get(b"authorization", b"")
        esquema, _, credencial = valor.partition(b" ")
        # compare_digest: el tiempo de la comparación no revela cuántos caracteres coinciden.
        return esquema.lower() == b"bearer" and hmac.compare_digest(credencial.strip(), self.token)

    def _mensaje_413(self) -> str:
        return f"La solicitud supera el tamaño máximo ({self.max_cuerpo_bytes // (1024 * 1024)} MB)."


async def _responder(send: Enviar, estado: int, detalle: str) -> None:
    """El mismo formato que los HTTPException de FastAPI ({"detail": ...}), que es lo que lee el backend."""
    cuerpo = json.dumps({"detail": detalle}, ensure_ascii=False).encode()
    cabeceras = [(b"content-type", b"application/json"), (b"content-length", str(len(cuerpo)).encode())]
    if estado == 401:
        cabeceras.append((b"www-authenticate", b"Bearer"))
    await send({"type": "http.response.start", "status": estado, "headers": cabeceras})
    await send({"type": "http.response.body", "body": cuerpo})
