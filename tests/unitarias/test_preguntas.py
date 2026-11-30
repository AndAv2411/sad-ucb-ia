"""Preguntas del cuestionario de control interno de la 3.1 (2026-11-30): la forma, la fuente, los repetidos,
el prompt por ciclo o de la entidad, y el contrato del endpoint."""

from app import preguntas
from app.preguntas import armar_prompt, como_pregunta, consultas_de_busqueda, depurar
from tests.conftest import fragmento

COSO = fragmento(
    2, None, titulo="Guía de control interno", contenido="Las conciliaciones bancarias se preparan cada mes."
)
NORMAS = [fragmento(1, "NIA 315", contenido="El auditor obtendrá conocimiento del control interno."), COSO]


def _p(**campos):
    base = {
        "pregunta": "¿Se concilian las cuentas bancarias cada mes?",
        "fuente": "F2",
        "justificacion": "Cubre el riesgo de pagos no registrados (entendimiento del ciclo).",
    }
    return base | campos


# --- La forma de la pregunta -------------------------------------------------------------------------------


def test_la_pregunta_queda_entre_signos_y_con_mayuscula():
    assert como_pregunta("se aprueban las compras por escrito") == "¿Se aprueban las compras por escrito?"
    assert como_pregunta("¿Existe un manual de funciones?") == "¿Existe un manual de funciones?"
    assert como_pregunta("  ¿¿Están numeradas las facturas??.") == "¿Están numeradas las facturas?"


def test_quita_vinetas_y_etiquetas():
    assert como_pregunta("1. ¿Se concilia el banco cada mes? (F1)") == "¿Se concilia el banco cada mes?"
    assert como_pregunta("- ¿Se registran las ventas a diario?") == "¿Se registran las ventas a diario?"


def test_descarta_las_muy_cortas_y_las_muy_largas():
    assert como_pregunta("¿Se concilia?") is None
    assert como_pregunta("") is None
    assert como_pregunta("¿Se " + "revisa " * 60 + "?") is None


# --- Depurar -----------------------------------------------------------------------------------------------


def test_la_fuente_es_la_del_fragmento_entregado():
    [s] = depurar({"sugerencias": [_p(fuente="F2")]}, NORMAS, [], 5)
    assert s["fuente"] == "Guía de control interno"
    [s] = depurar({"sugerencias": [_p(fuente="F1")]}, NORMAS, [], 5)
    assert s["fuente"] == "NIA 315"
    [s] = depurar({"sugerencias": [_p(fuente="F9")]}, NORMAS, [], 5)
    assert s["fuente"] is None


def test_no_repite_una_pregunta_del_cuestionario_ni_dos_veces_la_misma():
    existentes = ["¿Se concilian mensualmente las cuentas bancarias?"]
    respuesta = {
        "sugerencias": [
            _p(),
            _p(pregunta="¿Están separadas las funciones de compra y de pago?"),
            _p(pregunta="¿Están separadas las funciones de pago y de compra?"),
        ]
    }
    resultado = depurar(respuesta, NORMAS, existentes, 5)
    assert [s["pregunta"] for s in resultado] == ["¿Están separadas las funciones de compra y de pago?"]


def test_no_confunde_controles_distintos_del_mismo_tipo():
    respuesta = {
        "sugerencias": [
            _p(pregunta="¿Se aprueban las compras por escrito?"),
            _p(pregunta="¿Se aprueban las ventas al crédito por escrito?"),
        ]
    }
    assert len(depurar(respuesta, NORMAS, [], 5)) == 2


def test_respeta_el_maximo_y_descarta_lo_que_no_es_pregunta():
    respuesta = {
        "sugerencias": [
            "no es un objeto",
            _p(pregunta=""),
            _p(pregunta="¿Se aprueban las órdenes de compra por escrito?"),
            _p(pregunta="¿Se numeran correlativamente las notas de ingreso?"),
        ]
    }
    resultado = depurar(respuesta, NORMAS, [], 1)
    assert [s["pregunta"] for s in resultado] == ["¿Se aprueban las órdenes de compra por escrito?"]
    assert depurar({"sugerencias": "nada"}, NORMAS, [], 5) == []


def test_la_justificacion_sin_etiquetas_y_vacia_queda_null():
    [s] = depurar({"sugerencias": [_p(justificacion="Lo pide la guía (F2).")]}, NORMAS, [], 5)
    assert s["justificacion"] == "Lo pide la guía."
    [s] = depurar({"sugerencias": [_p(justificacion="")]}, NORMAS, [], 5)
    assert s["justificacion"] is None


# --- El prompt y la búsqueda -------------------------------------------------------------------------------


def test_el_prompt_del_ciclo_lleva_su_entendimiento_y_las_existentes():
    prompt = armar_prompt(
        "Compras y cuentas por pagar",
        "Sector: comercio",
        "Las compras las aprueba el gerente de ENTIDAD_01.",
        NORMAS,
        ["¿Existe un registro de proveedores?"],
        4,
    )
    assert "CICLO DE NEGOCIO DEL CUESTIONARIO: Compras y cuentas por pagar" in prompt
    assert "Las compras las aprueba el gerente de ENTIDAD_01." in prompt
    assert "- ¿Existe un registro de proveedores?" in prompt
    assert "[F1 · NIA 315]" in prompt
    assert "Sugiere 4 preguntas distintas de este ciclo" in prompt


def test_sin_ciclo_pregunta_por_el_control_interno_de_la_entidad():
    prompt = armar_prompt(None, "", "", [], [], 5)
    assert "CUESTIONARIO GENERAL DE LA ENTIDAD" in prompt
    assert "ambiente de control" in prompt
    assert "(sin datos)" in prompt
    assert "(no hay: fundamenta cada pregunta en los datos del proyecto)" in prompt
    assert "fuente (déjala vacía" in prompt


def test_sin_entendimiento_lo_dice():
    assert "(todavía no está descrito)" in armar_prompt("Ventas", "", "", NORMAS, [], 5)


def test_se_busca_por_el_ciclo_o_por_la_entidad():
    del_ciclo = consultas_de_busqueda("Tesorería", "Sector bancario", "El cajero deposita a diario.")
    assert "ciclo de Tesorería" in del_ciclo[0]
    assert any("El cajero deposita" in c for c in del_ciclo)
    de_la_entidad = consultas_de_busqueda(None, "", "")
    assert "ambiente de control" in de_la_entidad[0]
    assert (
        len(consultas_de_busqueda("Ventas", "x " * 900, "y " * 900, ["a", "b", "c"]))
        <= preguntas.MAX_CONSULTAS
    )


def test_el_sistema_pide_que_si_sea_la_respuesta_favorable():
    assert "«Sí» indique que el control existe" in preguntas.SISTEMA
    assert "deja la fuente vacía" in preguntas.SISTEMA_SIN_NORMAS


# --- El endpoint -------------------------------------------------------------------------------------------


def _pedir(cliente, **extra):
    cuerpo = {
        "proyecto_id": 3,
        "perfil_entidad": {"sector_economico": "Transporte"},
        "ciclo": "Compras",
        "entendimiento": "PERSONA_01 aprueba las compras de ENTIDAD_01.",
        "preguntas_existentes": ["¿Existe un registro de proveedores?"],
    } | extra
    return cliente.post("/ia/sugerir-preguntas-control", json=cuerpo)


def test_endpoint_devuelve_las_preguntas_depuradas(cliente_ia, repositorio, llm):
    repositorio.recuperables = [fragmento(1, "NIA 315", contenido="Texto de la NIA 315. " * 5)]
    llm.respuesta = {"sugerencias": [_p(fuente="F1")]}
    r = _pedir(cliente_ia)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["sugerencias"] == [
        {
            "pregunta": "¿Se concilian las cuentas bancarias cada mes?",
            "fuente": "NIA 315",
            "justificacion": "Cubre el riesgo de pagos no registrados (entendimiento del ciclo).",
        }
    ]
    assert cuerpo["respaldo"] == "NORMATIVO"
    assert "PERSONA_01 aprueba las compras de ENTIDAD_01." in cuerpo["prompt_usado"]
    sistema, _, esquema = llm.pedidos[0]
    assert sistema == preguntas.SISTEMA
    assert esquema["properties"]["sugerencias"]["minItems"] == 5
    assert "minItems" not in preguntas.ESQUEMA["properties"]["sugerencias"]


def test_endpoint_sin_ciclo_y_sin_base(cliente_ia, repositorio, llm):
    repositorio.recuperables = []
    llm.respuesta = {"sugerencias": [_p(fuente="F1")]}
    r = _pedir(cliente_ia, ciclo=None, entendimiento=None)
    assert r.status_code == 200
    assert r.json()["respaldo"] == "BASE_VACIA"
    assert r.json()["sugerencias"][0]["fuente"] is None
    assert llm.pedidos[0][0] == preguntas.SISTEMA_SIN_NORMAS
    assert "CUESTIONARIO GENERAL DE LA ENTIDAD" in llm.pedidos[0][1]


def test_endpoint_limita_el_maximo(cliente_ia):
    assert _pedir(cliente_ia, maximo=9).status_code == 422


def test_endpoint_sin_modelo_responde_503(cliente_ia, llm):
    from app.llm import ProveedorNoDisponible

    llm.error = ProveedorNoDisponible("caído")
    assert _pedir(cliente_ia).status_code == 503
