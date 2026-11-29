"""El adaptador de Gemini contra un transporte HTTP simulado: qué le pide a la API y cómo lee la respuesta.
No sale a internet: la prueba contra Gemini de verdad se hace al desplegar, con la clave."""

import json

import httpx
import pytest

from app.config import Configuracion
from app.llm import ProveedorNoDisponible, crear_proveedor
from app.llm.gemini import ProveedorGemini

ESQUEMA = {"type": "object", "properties": {"sugerencias": {"type": "array"}}, "required": ["sugerencias"]}
# Las esperas entre reintentos se anotan en vez de dormir: las pruebas no tardan, y se puede ver cuánto se
# esperó.
ESPERAS: list[float] = []


@pytest.fixture(autouse=True)
def _sin_esperas():
    ESPERAS.clear()


def _proveedor(manejador):
    return ProveedorGemini(
        url="https://gemini.test/v1beta",
        modelo="gemini-3.5-flash-lite",
        clave="clave-de-prueba",
        temperatura=0.2,
        timeout=5,
        transporte=httpx.MockTransport(manejador),
        esperar=ESPERAS.append,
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


# ── Revisión del 2026-11-29: reintentos ante una falla pasajera de Gemini
# ─────────────────────────────────────────── El 26/11 la primera consulta del día dio 503 «high demand» y el
# estudiante lo vio como una falla; reintentar a mano funcionaba. Ahora el servicio reintenta solo, con una
# espera corta, ante un 5xx o una conexión que no se abrió.


def _secuencia(*respuestas):
    llamadas = []

    def manejador(peticion):
        llamadas.append(peticion)
        r = respuestas[min(len(llamadas), len(respuestas)) - 1]
        if isinstance(r, Exception):
            raise r
        return r

    return manejador, llamadas


@pytest.mark.parametrize("codigo", [500, 502, 503, 504])
def test_un_5xx_pasajero_se_reintenta_y_la_consulta_sale(codigo):
    manejador, llamadas = _secuencia(
        httpx.Response(codigo, json={"error": {"message": "The model is overloaded"}}),
        _respuesta({"sugerencias": [{"titulo": "ok"}]}),
    )
    assert _proveedor(manejador).generar_json("s", "u", ESQUEMA) == {"sugerencias": [{"titulo": "ok"}]}
    assert len(llamadas) == 2
    assert len(ESPERAS) == 1


def test_si_el_5xx_sigue_se_rinde_despues_de_tres_intentos():
    manejador, llamadas = _secuencia(httpx.Response(503, json={"error": {"message": "high demand"}}))
    with pytest.raises(ProveedorNoDisponible, match="503"):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)
    assert len(llamadas) == 3
    assert ESPERAS == sorted(ESPERAS) and len(ESPERAS) == 2


def test_una_conexion_que_no_se_abrio_tambien_se_reintenta():
    manejador, llamadas = _secuencia(httpx.ConnectError("sin conexión"), _respuesta({"sugerencias": []}))
    assert _proveedor(manejador).generar_json("s", "u", ESQUEMA) == {"sugerencias": []}
    assert len(llamadas) == 2


@pytest.mark.parametrize("codigo", [400, 401, 403, 404, 429])
def test_un_4xx_no_se_reintenta(codigo):
    """Un 429 es la cuota agotada: reintentar al instante solo gasta más. Un 400 o un 403 no cambian solos."""
    manejador, llamadas = _secuencia(httpx.Response(codigo, json={"error": {"message": "no"}}))
    with pytest.raises(ProveedorNoDisponible):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)
    assert len(llamadas) == 1


def test_un_429_se_anota_como_cuota_agotada():
    manejador, _ = _secuencia(httpx.Response(429, json={"error": {"message": "Resource has been exhausted"}}))
    with pytest.raises(ProveedorNoDisponible, match="cuota"):
        _proveedor(manejador).generar_json("s", "u", ESQUEMA)


def test_gemini_tiene_su_propio_tope_de_espera_mas_corto_que_el_del_modelo_local():
    """240 s es la medida de Ollama en frío; Gemini responde en 4 a 7 s. Con tres intentos, el peor caso tiene
    que quedar por debajo del tope del backend (5 min)."""
    config = Configuracion(llm_proveedor="gemini", gemini_clave="k")
    proveedor = crear_proveedor(config)
    assert proveedor._http.timeout.read == config.gemini_timeout_segundos
    assert config.gemini_timeout_segundos * 3 + 10 < 300
