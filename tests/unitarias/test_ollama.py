"""El adaptador de Ollama contra un transporte HTTP simulado: qué le pide al modelo y cómo lee la
respuesta."""

import json

import httpx
import pytest

from app.config import Configuracion
from app.llm import ProveedorNoDisponible, crear_proveedor
from app.llm.ollama import ProveedorOllama

ESQUEMA = {"type": "object", "properties": {"sugerencias": {"type": "array"}}, "required": ["sugerencias"]}


def _proveedor(manejador):
    return ProveedorOllama(
        url="http://ollama",
        modelo="llama3.1:8b",
        contexto=4096,
        temperatura=0.2,
        mantener_cargado="30m",
        timeout=5,
        transporte=httpx.MockTransport(manejador),
    )


def test_pide_la_salida_restringida_al_esquema_y_con_el_contexto_medido():
    recibido = {}

    def manejador(peticion):
        recibido.update(json.loads(peticion.content))
        return httpx.Response(200, json={"message": {"content": json.dumps({"sugerencias": []})}})

    _proveedor(manejador).generar_json("sistema", "usuario", ESQUEMA)
    assert recibido["format"] == ESQUEMA
    assert recibido["options"]["num_ctx"] == 4096
    assert recibido["keep_alive"] == "30m"
    assert recibido["stream"] is False
    assert [m["role"] for m in recibido["messages"]] == ["system", "user"]


def test_devuelve_el_objeto_que_respondio_el_modelo():
    respuesta = {"sugerencias": [{"descripcion": "Ingresos sin respaldo", "referencia_nia": "NIA 240"}]}

    def manejador(_):
        return httpx.Response(200, json={"message": {"content": json.dumps(respuesta)}})

    assert _proveedor(manejador).generar_json("s", "u", ESQUEMA) == respuesta


def test_una_respuesta_que_no_es_json_no_se_disfraza_de_valida():
    def manejador(_):
        return httpx.Response(200, json={"message": {"content": "Aquí tienes los riesgos: 1) ..."}})

    with pytest.raises(ProveedorNoDisponible):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_ollama_caido_es_proveedor_no_disponible():
    def manejador(peticion):
        raise httpx.ConnectError("sin conexión", request=peticion)

    with pytest.raises(ProveedorNoDisponible):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_la_precarga_deja_el_modelo_en_memoria():
    recibido = {}

    def manejador(peticion):
        recibido["ruta"] = peticion.url.path
        recibido.update(json.loads(peticion.content))
        return httpx.Response(200, json={})

    _proveedor(manejador).precargar()
    assert recibido["ruta"] == "/api/generate"
    assert recibido["keep_alive"] == "30m"
    assert "prompt" not in recibido


def test_el_estado_avisa_si_falta_el_modelo():
    def manejador(_):
        return httpx.Response(200, json={"models": [{"name": "otro:7b"}]})

    estado = _proveedor(manejador).estado()
    assert estado["disponible"] is False
    assert "ollama pull llama3.1:8b" in estado["motivo"]


def test_el_estado_confirma_el_modelo_presente():
    def manejador(_):
        return httpx.Response(200, json={"models": [{"name": "llama3.1:8b"}]})

    assert _proveedor(manejador).estado()["disponible"] is True


def test_el_proveedor_se_elige_por_configuracion():
    assert crear_proveedor(Configuracion(llm_proveedor="ollama")).nombre == "ollama"
    with pytest.raises(ValueError, match="Existen 'ollama' y 'gemini'"):
        crear_proveedor(Configuracion(llm_proveedor="otro"))
