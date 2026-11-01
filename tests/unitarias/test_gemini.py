"""El adaptador de Gemini contra un transporte HTTP simulado: qué le pide a la API y cómo lee la respuesta.
No sale a internet: la prueba contra Gemini de verdad se hace al desplegar, con la clave."""

import json

import httpx
import pytest

from app.config import Configuracion
from app.llm import ProveedorNoDisponible, crear_proveedor
from app.llm.gemini import ProveedorGemini

ESQUEMA = {"type": "object", "properties": {"sugerencias": {"type": "array"}}, "required": ["sugerencias"]}


def _proveedor(manejador):
    return ProveedorGemini(
        url="https://gemini.test/v1beta",
        modelo="gemini-3.5-flash-lite",
        clave="clave-de-prueba",
        temperatura=0.2,
        timeout=5,
        transporte=httpx.MockTransport(manejador),
    )


def _respuesta(objeto, fin="STOP", **extra):
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(objeto)}]}, "finishReason": fin}],
            "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 300},
            **extra,
        },
    )


def test_pide_la_salida_restringida_al_esquema_con_el_sistema_aparte():
    recibido = {}

    def manejador(peticion):
        recibido["ruta"] = peticion.url.path
        recibido["clave"] = peticion.headers.get("x-goog-api-key")
        recibido["consulta"] = str(peticion.url.query)
        recibido.update(json.loads(peticion.content))
        return _respuesta({"sugerencias": []})

    _proveedor(manejador).generar_json("sistema", "usuario", ESQUEMA)
    assert recibido["ruta"] == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert recibido["generationConfig"]["responseJsonSchema"] == ESQUEMA
    assert recibido["generationConfig"]["responseMimeType"] == "application/json"
    assert recibido["generationConfig"]["temperature"] == 0.2
    assert recibido["systemInstruction"]["parts"][0]["text"] == "sistema"
    assert recibido["contents"] == [{"role": "user", "parts": [{"text": "usuario"}]}]


def test_la_clave_va_en_la_cabecera_y_nunca_en_la_url():
    recibido = {}

    def manejador(peticion):
        recibido["clave"] = peticion.headers.get("x-goog-api-key")
        recibido["url"] = str(peticion.url)
        return _respuesta({"sugerencias": []})

    _proveedor(manejador).generar_json("s", "u", ESQUEMA)
    assert recibido["clave"] == "clave-de-prueba"
    assert "clave-de-prueba" not in recibido["url"]


def test_devuelve_el_objeto_que_respondio_el_modelo():
    objeto = {"sugerencias": [{"descripcion": "Ingresos sin respaldo", "fuente": "F1"}]}
    assert _proveedor(lambda _: _respuesta(objeto)).generar_json("s", "u", ESQUEMA) == objeto


def test_une_las_partes_del_texto_y_salta_el_razonamiento():
    def manejador(_):
        partes = [{"text": "pensando…", "thought": True}, {"text": '{"sugerencias":'}, {"text": " []}"}]
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": partes}, "finishReason": "STOP"}]}
        )

    assert _proveedor(manejador).generar_json("s", "u", ESQUEMA) == {"sugerencias": []}


def test_una_respuesta_cortada_no_se_hace_pasar_por_completa():
    with pytest.raises(ProveedorNoDisponible, match="MAX_TOKENS"):
        _proveedor(lambda _: _respuesta({"sugerencias": []}, fin="MAX_TOKENS")).generar_json(
            "s", "u", ESQUEMA
        )


def test_una_consulta_bloqueada_es_proveedor_no_disponible():
    def manejador(_):
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    with pytest.raises(ProveedorNoDisponible, match="SAFETY"):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_un_texto_que_no_es_json_no_se_disfraza_de_valido():
    def manejador(_):
        partes = [{"text": "Aquí tienes los riesgos: 1) ..."}]
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": partes}, "finishReason": "STOP"}]}
        )

    with pytest.raises(ProveedorNoDisponible, match="no es el JSON"):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_sin_candidatos_es_proveedor_no_disponible():
    with pytest.raises(ProveedorNoDisponible):
        _proveedor(lambda _: httpx.Response(200, json={"candidates": []})).generar_json("s", "u", ESQUEMA)


def test_un_error_de_la_api_lleva_el_mensaje_de_google():
    def manejador(_):
        return httpx.Response(429, json={"error": {"code": 429, "message": "Resource has been exhausted"}})

    with pytest.raises(ProveedorNoDisponible, match="429: Resource has been exhausted"):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_sin_conexion_es_proveedor_no_disponible():
    def manejador(peticion):
        raise httpx.ConnectError("sin conexión", request=peticion)

    with pytest.raises(ProveedorNoDisponible):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_precargar_no_llama_a_nada():
    def manejador(_):
        raise AssertionError("no tenía que llamar")

    _proveedor(manejador).precargar()


@pytest.mark.parametrize(
    ("codigo", "disponible", "motivo"),
    [(200, True, None), (404, False, "no tiene el modelo"), (403, False, "rechazó la clave")],
)
def test_el_estado_dice_por_que_no_esta_disponible(codigo, disponible, motivo):
    estado = _proveedor(lambda _: httpx.Response(codigo, json={})).estado()
    assert estado["proveedor"] == "gemini"
    assert estado["disponible"] is disponible
    if motivo:
        assert motivo in estado["motivo"]


def test_gemini_se_elige_por_configuracion_y_exige_la_clave():
    with pytest.raises(ValueError, match="SAD_UCB_IA_GEMINI_CLAVE"):
        crear_proveedor(Configuracion(llm_proveedor="gemini", gemini_clave=""))
    proveedor = crear_proveedor(Configuracion(llm_proveedor="gemini", gemini_clave="x", gemini_modelo="m"))
    assert proveedor.nombre == "gemini"
    assert proveedor.modelo == "m"


def test_la_clave_no_aparece_si_se_imprime_la_configuracion():
    config = Configuracion(llm_proveedor="gemini", gemini_clave="secreta")
    assert "secreta" not in repr(config)
    assert "secreta" not in str(config.model_dump())


def _pedido(razonamiento, **extra):
    recibido = {}

    def manejador(peticion):
        recibido.update(json.loads(peticion.content))
        return _respuesta({"sugerencias": []})

    ProveedorGemini(
        url="https://gemini.test/v1beta",
        modelo="gemini-3.5-flash-lite",
        clave="k",
        temperatura=0.2,
        timeout=5,
        transporte=httpx.MockTransport(manejador),
        razonamiento=razonamiento,
        **extra,
    ).generar_json("s", "u", ESQUEMA)
    return recibido["generationConfig"]


def test_pide_el_nivel_de_razonamiento_configurado():
    assert _pedido("Low")["thinkingConfig"] == {"thinkingLevel": "low"}


def test_sin_nivel_de_razonamiento_usa_el_del_modelo():
    assert "thinkingConfig" not in _pedido("")


def test_el_razonamiento_por_defecto_es_low_y_llega_al_proveedor():
    proveedor = crear_proveedor(Configuracion(llm_proveedor="gemini", gemini_clave="x"))
    assert proveedor._razonamiento == "low"


def test_pide_el_tope_de_salida_configurado():
    assert _pedido("", max_salida=8192)["maxOutputTokens"] == 8192


def test_sin_tope_de_salida_no_lo_manda():
    assert "maxOutputTokens" not in _pedido("")


def test_el_tope_de_salida_por_defecto_llega_al_proveedor():
    proveedor = crear_proveedor(Configuracion(llm_proveedor="gemini", gemini_clave="k"))
    assert proveedor._max_salida == 8192
