"""Sugerencia de procedimientos (5.1): la traducción R1 → id, la aserción cerrada, los topes y el contrato."""

from app import procedimientos
from app.procedimientos import RiesgoEntrada, armar_prompt, consultas_de_busqueda, depurar
from tests.conftest import fragmento

NORMAS = [fragmento(1, "NIA 330"), fragmento(2, "NIA 505")]
RIESGOS = [
    RiesgoEntrada(41, "Saldos de clientes no confirmados", "Cuentas por cobrar", "ALTO"),
    RiesgoEntrada(57, "Corte de facturación sin control al cierre", "Ingresos", None),
]


def _p(riesgo="R1", **campos):
    base = {
        "riesgo": riesgo,
        "procedimiento": "Enviar confirmaciones externas de saldos a una muestra de clientes al cierre.",
        "asercion": "EXISTENCIA",
        "referencia_nia": "NIA 505",
        "justificacion": "La entidad nunca confirma saldos.",
    }
    return base | campos


def test_traduce_la_etiqueta_al_id_del_riesgo():
    [s] = depurar(
        {"sugerencias": [_p("R2", procedimiento="Probar el corte en las últimas facturas")]},
        RIESGOS,
        NORMAS,
        [],
        6,
        2,
    )
    assert s["riesgo_id"] == 57


def test_acepta_la_etiqueta_con_corchetes_o_minusculas():
    [s] = depurar({"sugerencias": [_p("[r1]")]}, RIESGOS, NORMAS, [], 6, 2)
    assert s["riesgo_id"] == 41


def test_descarta_lo_que_no_responde_a_un_riesgo_enviado():
    assert depurar({"sugerencias": [_p("R9"), _p("41")]}, RIESGOS, NORMAS, [], 6, 2) == []


def test_una_asercion_fuera_de_la_lista_queda_vacia():
    [s] = depurar({"sugerencias": [_p(asercion="VERACIDAD")]}, RIESGOS, NORMAS, [], 6, 2)
    assert s["asercion"] is None


def test_la_cita_se_comprueba_contra_los_fragmentos():
    [s] = depurar({"sugerencias": [_p(referencia_nia="NIA 700")]}, RIESGOS, NORMAS, [], 6, 2)
    assert s["referencia_nia"] is None


def test_respeta_el_tope_por_riesgo_y_el_total():
    distintos = [
        "Confirmar saldos con clientes mayoristas",
        "Revisar cobros posteriores al cierre",
        "Analizar la antigüedad de la cartera vencida",
    ]
    respuesta = {"sugerencias": [_p(procedimiento=d) for d in distintos]}
    assert len(depurar(respuesta, RIESGOS, NORMAS, [], 6, 2)) == 2
    assert len(depurar(respuesta, RIESGOS, NORMAS, [], 1, 2)) == 1


def test_no_repite_un_procedimiento_que_el_programa_ya_tiene():
    existentes = ["Enviar confirmaciones externas de saldos a una muestra de clientes al cierre"]
    assert depurar({"sugerencias": [_p()]}, RIESGOS, NORMAS, existentes, 6, 2) == []


def test_cada_riesgo_busca_por_su_cuenta_ademas_del_tema():
    consultas = consultas_de_busqueda(RIESGOS)
    assert consultas[0] == procedimientos.CONSULTA_BASE
    assert consultas[1] == "Cuentas por cobrar: Saldos de clientes no confirmados"
    assert len(consultas) == 3


def test_el_prompt_nombra_los_riesgos_por_etiqueta_y_con_su_nivel():
    prompt = armar_prompt(RIESGOS, NORMAS, ["Procedimiento viejo"], 6, 2)
    assert "[R1] Saldos de clientes no confirmados (Cuentas por cobrar, nivel alto)" in prompt
    assert "[R2] Corte de facturación sin control al cierre (Ingresos)" in prompt
    assert "Procedimiento viejo" in prompt
    assert "41" not in prompt


def test_la_cuenta_solo_vale_para_un_riesgo_sin_ciclo():
    sin_ciclo = [RiesgoEntrada(70, "Provisiones subestimadas", None, "ALTO")]
    respuesta = {"sugerencias": [_p(cuenta="  Provisiones   para beneficios sociales ")]}
    [s] = depurar(respuesta, sin_ciclo, NORMAS, [], 6, 2)
    assert s["cuenta"] == "Provisiones para beneficios sociales"
    # Con ciclo, el procedimiento va en el ciclo del riesgo: la cuenta se ignora.
    [s] = depurar({"sugerencias": [_p(cuenta="Clientes")]}, RIESGOS, NORMAS, [], 6, 2)
    assert s["cuenta"] is None


def test_sin_cuenta_o_con_una_demasiado_larga():
    sin_ciclo = [RiesgoEntrada(70, "Provisiones subestimadas", None, "ALTO")]
    [s] = depurar({"sugerencias": [_p()]}, sin_ciclo, NORMAS, [], 6, 2)
    assert s["cuenta"] is None
    [s] = depurar({"sugerencias": [_p(cuenta="x" * 300)]}, sin_ciclo, NORMAS, [], 6, 2)
    assert len(s["cuenta"]) == procedimientos.MAX_CUENTA


def test_el_prompt_pide_la_cuenta_solo_para_los_riesgos_sin_ciclo():
    riesgos = [*RIESGOS, RiesgoEntrada(70, "Provisiones subestimadas", None, "ALTO")]
    prompt = armar_prompt(riesgos, NORMAS, [], 6, 2)
    assert "[R3] Provisiones subestimadas (nivel alto) [sin ciclo: indica la cuenta]" in prompt
    assert "[R1] Saldos de clientes no confirmados (Cuentas por cobrar, nivel alto)\n" in prompt
    assert "cuenta" not in procedimientos.ESQUEMA["properties"]["sugerencias"]["items"]["required"]


def test_el_esquema_restringe_la_asercion():
    item = procedimientos.ESQUEMA["properties"]["sugerencias"]["items"]["properties"]
    assert item["asercion"]["enum"] == procedimientos.ASERCIONES


# --- El endpoint ------------------------------------------------------------------------------------------


def _pedir(cliente, **extra):
    cuerpo = {
        "proyecto_id": 3,
        "riesgos": [{"id": 41, "descripcion": "Saldos de ENTIDAD_01 no confirmados", "nivel": "ALTO"}],
    } | extra
    return cliente.post("/ia/sugerir-procedimientos", json=cuerpo)


def test_endpoint_devuelve_los_procedimientos_depurados(cliente_ia, llm):
    llm.respuesta = {"sugerencias": [_p(referencia_nia="NIA 330")]}
    r = _pedir(cliente_ia)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["sugerencias"][0]["riesgo_id"] == 41
    assert cuerpo["sugerencias"][0]["asercion"] == "EXISTENCIA"
    assert "Saldos de ENTIDAD_01 no confirmados" in cuerpo["prompt_usado"]
    _, _, esquema = llm.pedidos[0]
    assert esquema is procedimientos.ESQUEMA


def test_endpoint_sin_riesgos_es_422(cliente_ia):
    assert _pedir(cliente_ia, riesgos=[]).status_code == 422


def test_endpoint_con_base_vacia_responde_sin_normas(cliente_ia, repositorio, llm):
    """Hasta el 2026-10-08 era un 409."""
    repositorio.recuperables = []
    llm.respuesta = {"sugerencias": [_p(referencia_nia="NIA 330")]}
    r = _pedir(cliente_ia)
    assert r.status_code == 200
    assert r.json()["respaldo"] == "BASE_VACIA"
    assert r.json()["sugerencias"][0]["referencia_nia"] is None
    sistema, usuario, _ = llm.pedidos[0]
    assert sistema == procedimientos.SISTEMA_SIN_NORMAS
    assert "(no hay: fundamenta cada procedimiento en los datos del proyecto)" in usuario
    assert "déjala vacía" in usuario


def test_endpoint_con_normas_tiene_respaldo_normativo(cliente_ia, llm):
    assert _pedir(cliente_ia).json()["respaldo"] == "NORMATIVO"
    assert llm.pedidos[0][0] == procedimientos.SISTEMA


def test_quita_las_etiquetas_del_texto_y_conserva_la_fuente():
    [s] = depurar(
        {
            "sugerencias": [
                _p(
                    "R1",
                    procedimiento="Confirmar saldos con clientes (F1)",
                    justificacion="Responde al riesgo (R1), según F1.",
                    fuente="F1",
                )
            ]
        },
        RIESGOS,
        NORMAS,
        [],
        6,
        2,
    )
    assert s["procedimiento"] == "Confirmar saldos con clientes"
    assert s["justificacion"] == "Responde al riesgo."
    assert s["referencia_nia"]
