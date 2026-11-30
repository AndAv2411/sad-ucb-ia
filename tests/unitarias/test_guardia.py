"""La puerta del servicio (revisión del 2026-11-29): token compartido (#1), tope del cuerpo (#13) y
documentación apagada (#14)."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Configuracion
from app.main import crear_app

TOKEN = "un-token-largo-de-prueba"
MB = 1024 * 1024


@pytest.fixture
def armar(repositorio, embebedor):
    clientes = []

    def _armar(**config) -> TestClient:
        app = crear_app(Configuracion(**config), embebedor=embebedor, repositorio=repositorio, usar_llm=False)
        c = TestClient(app)
        c.__enter__()
        clientes.append(c)
        return c

    yield _armar
    for c in clientes:
        c.__exit__(None, None, None)


# --- #1 Token compartido ------------------------------------------------------------------------------------


def test_con_token_configurado_sin_cabecera_responde_401(armar):
    c = armar(token=SecretStr(TOKEN))
    r = c.get("/ia/base")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert "token" in r.json()["detail"]


def test_con_token_equivocado_responde_401(armar):
    c = armar(token=SecretStr(TOKEN))
    assert c.get("/ia/base", headers={"Authorization": "Bearer otro"}).status_code == 401
    # El token correcto con otro esquema tampoco vale.
    assert c.get("/ia/base", headers={"Authorization": f"Basic {TOKEN}"}).status_code == 401


def test_con_el_token_correcto_atiende(armar):
    c = armar(token=SecretStr(TOKEN))
    r = c.get("/ia/base", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    assert "documentos" in r.json()


def test_el_token_se_exige_tambien_en_las_sugerencias_y_al_indexar(armar):
    c = armar(token=SecretStr(TOKEN))
    assert c.post("/ia/sugerir-riesgos", json={"proyecto_id": 1}).status_code == 401
    assert c.post("/ia/documentos/1", files={"archivo": ("a.txt", b"x", "text/plain")}).status_code == 401
    assert c.delete("/ia/documentos/1").status_code == 401


def test_la_salud_queda_abierta_aunque_haya_token(armar):
    c = armar(token=SecretStr(TOKEN))
    assert c.get("/health").status_code == 200


def test_sin_token_configurado_no_se_exige_cabecera(armar):
    assert armar().get("/ia/base").status_code == 200


def test_sin_token_configurado_lo_avisa_al_arrancar(armar, caplog):
    with caplog.at_level("WARNING", logger="sad_ucb_ia"):
        armar()
    assert any("SAD_UCB_IA_TOKEN" in m for m in caplog.messages)


# --- #13 Tope del cuerpo ------------------------------------------------------------------------------------


def test_un_cuerpo_declarado_mas_grande_que_el_tope_da_413_sin_leerlo(armar):
    c = armar(max_tamano_bytes=10)
    tope = Configuracion(max_tamano_bytes=10).max_cuerpo_bytes
    r = c.post("/ia/sugerir-riesgos", content=b"x" * (tope + 1), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert "tamaño máximo" in r.json()["detail"]


def test_un_cuerpo_por_partes_que_pasa_el_tope_da_413(armar):
    c = armar(max_tamano_bytes=10)

    def partes():  # sin Content-Length: se manda por partes y se corta al pasarse
        for _ in range(3):
            yield b"x" * MB

    r = c.post("/ia/sugerir-riesgos", content=partes(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert "tamaño máximo" in r.json()["detail"]


def test_un_archivo_por_partes_que_pasa_el_tope_da_413(armar):
    c = armar(max_tamano_bytes=10)
    limite = "limite123"

    def partes():
        yield (
            f'--{limite}\r\nContent-Disposition: form-data; name="archivo"; filename="a.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        for _ in range(3):
            yield b"x" * MB
        yield f"\r\n--{limite}--\r\n".encode()

    tipo = f"multipart/form-data; boundary={limite}"
    r = c.post("/ia/extraer-texto", content=partes(), headers={"Content-Type": tipo})
    assert r.status_code == 413


def test_un_content_length_invalido_da_400(armar):
    c = armar()
    cabeceras = {"Content-Length": "abc", "Content-Type": "application/json"}
    r = c.post("/ia/sugerir-riesgos", content=b"{}", headers=cabeceras)
    assert r.status_code == 400


def test_el_tope_deja_pasar_un_documento_del_tamano_maximo():
    assert Configuracion().max_cuerpo_bytes == 26 * MB


def test_bajo_el_tope_la_solicitud_llega_normal(armar):
    # Sin modelo de lenguaje: el 503 muestra que la guardia la dejó pasar hasta el endpoint.
    r = armar().post("/ia/sugerir-riesgos", json={"proyecto_id": 1})
    assert r.status_code == 503


# --- #14 Documentación --------------------------------------------------------------------------------------


@pytest.mark.parametrize("ruta", ["/docs", "/redoc", "/openapi.json"])
def test_la_documentacion_esta_apagada_por_defecto(armar, ruta):
    assert armar().get(ruta).status_code == 404


def test_la_documentacion_se_enciende_a_proposito(armar):
    c = armar(documentacion=True)
    assert c.get("/docs").status_code == 200
    assert c.get("/openapi.json").json()["info"]["title"] == "SAD-UCB · servicio de IA"


def test_con_token_la_documentacion_encendida_tambien_lo_pide(armar):
    c = armar(documentacion=True, token=SecretStr(TOKEN))
    assert c.get("/openapi.json").status_code == 401
