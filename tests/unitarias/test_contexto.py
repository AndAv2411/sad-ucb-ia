"""El contexto adicional del proyecto (2026-09-29): cómo entra al prompt y a la búsqueda."""

from decimal import Decimal

from app.contexto import MAX_CUENTAS, MAX_HALLAZGOS, ContextoProyecto, consultas, secciones
from app.procedimientos import RiesgoEntrada
from app.procedimientos import armar_prompt as prompt_procedimientos


def _contexto(**campos):
    base = {
        "materialidad": {
            "punto_referencia": "Ingresos",
            "moneda": "BOB",
            "global": "1965925.82",
            "desempeno": "1474444.37",
            "cuentas": [
                {"cuenta": "Maquinaria", "saldo": "18506163.26"},
                {"cuenta": "Cuentas por cobrar comerciales", "saldo": "5278840.62"},
            ],
        },
        "alcance": {
            "objetivo_principal": "Opinar sobre los EEFF de ENTIDAD_01",
            "alcance_trabajo": "Ciclo de ventas",
        },
        "hallazgos": ["Condición: Facturas sin firma; efecto: Ingresos sobrevaluados"],
        "observaciones": [
            {"subfase": "1.2 Naturaleza de la entidad", "comentario": "Considerar la consignación"}
        ],
    }
    return ContextoProyecto.model_validate(base | campos)


def test_cada_fuente_es_una_seccion_rotulada():
    bloques, recortado = secciones(_contexto())
    texto = "\n".join(bloques)
    assert not recortado
    assert [b.split(":")[0] for b in bloques] == [
        "MATERIALIDAD (4.1)",
        "ALCANCE Y OBJETIVOS DEL ENCARGO (2.1)",
        "HALLAZGOS YA REGISTRADOS",
        "OBSERVACIONES DEL REVISOR",
    ]
    assert "Materialidad global: Bs 1.965.926" in texto
    assert "- [1.2 Naturaleza de la entidad] Considerar la consignación" in texto


def test_el_enfoque_de_la_auditoria_entra_con_el_alcance():
    """2.1 suma «Enfoque de la auditoría» (2026-10-01): también le sirve a la IA, y alcanza solo."""
    con = "\n".join(secciones(_contexto(alcance={"enfoque_auditoria": "Basado en riesgos"}))[0])
    assert "ALCANCE Y OBJETIVOS DEL ENCARGO (2.1):\nEnfoque de la auditoría: Basado en riesgos" in con


def test_las_cuentas_van_de_mayor_a_menor_saldo_y_con_tope():
    muchas = [{"cuenta": f"Cuenta {i}", "saldo": str(i * 1000)} for i in range(1, 16)]
    bloques, _ = secciones(_contexto(materialidad={"moneda": "USD", "global": "1", "cuentas": muchas}))
    lineas = [linea for linea in bloques[0].splitlines() if linea.startswith("- ")]
    assert len(lineas) == MAX_CUENTAS
    assert lineas[0] == "- Cuenta 15: US$ 15.000"


def test_una_seccion_larga_se_recorta_sin_llevarse_a_las_demas():
    largos = ["Condición: " + "x" * 400 for _ in range(5)]
    bloques, recortado = secciones(_contexto(hallazgos=largos))
    assert recortado
    hallazgos = next(b for b in bloques if b.startswith("HALLAZGOS"))
    assert len(hallazgos) <= len("HALLAZGOS YA REGISTRADOS:\n") + MAX_HALLAZGOS + len(" […]")
    assert any(b.startswith("OBSERVACIONES") for b in bloques)


def test_sin_contexto_no_hay_secciones_ni_consultas():
    assert secciones(None) == ([], False)
    assert secciones(ContextoProyecto()) == ([], False)
    assert consultas(None) == []


def test_las_cuentas_materiales_se_usan_para_buscar_en_las_nia():
    [cuentas, alcance] = consultas(_contexto())
    assert cuentas == (
        "Riesgos de incorrección material en las cuentas Maquinaria, Cuentas por cobrar comerciales"
    )
    assert alcance == "Ciclo de ventas"


def test_el_muestreo_entra_solo_si_viene():
    bloques, _ = secciones(
        _contexto(
            muestreo={
                "cuenta_examinada": "Cuentas por cobrar",
                "tamano_muestra": 45,
                "monto_poblacion": "9378340.91",
            }
        )
    )
    muestreo = next(b for b in bloques if b.startswith("MUESTREO"))
    assert "Cuenta examinada: Cuentas por cobrar" in muestreo
    assert "Tamaño de la muestra: 45" in muestreo
    assert "9.378.341" in muestreo


def test_el_riesgo_lleva_su_deteccion_estrategia_y_comentarios_al_prompt():
    riesgo = RiesgoEntrada(
        1, "Cartera incobrable", "Cuentas por cobrar", "ALTO", "BAJO", "Confirmar saldos", "Sin conciliar"
    )
    prompt = prompt_procedimientos(
        [riesgo], [], [], 4, 2, ["MATERIALIDAD (4.1):\nMaterialidad de desempeño: Bs 10"]
    )
    assert "[R1] Cartera incobrable (Cuentas por cobrar, nivel alto, detección aceptada bajo)" in prompt
    assert "Estrategia de auditoría: Confirmar saldos" in prompt
    assert "Comentarios: Sin conciliar" in prompt
    assert "Materialidad de desempeño: Bs 10" in prompt


# --- Por HTTP -----------------------------------------------------------------------------------------------


def test_sugerir_riesgos_mete_el_contexto_en_el_prompt(cliente_ia, llm):
    r = cliente_ia.post(
        "/ia/sugerir-riesgos",
        json={"proyecto_id": 1, "contexto": _contexto().model_dump(by_alias=True, mode="json")},
    )
    assert r.status_code == 200
    _, usuario, _ = llm.pedidos[0]
    for esperado in (
        "MATERIALIDAD (4.1)",
        "Maquinaria",
        "HALLAZGOS YA REGISTRADOS",
        "Considerar la consignación",
    ):
        assert esperado in usuario


def test_sugerir_procedimientos_acepta_el_contexto_y_los_campos_del_riesgo(cliente_ia, llm):
    r = cliente_ia.post(
        "/ia/sugerir-procedimientos",
        json={
            "proyecto_id": 1,
            "riesgos": [
                {"id": 7, "descripcion": "Cartera incobrable", "deteccion": "BAJO", "estrategia": "Confirmar"}
            ],
            "contexto": {"muestreo": {"cuenta_examinada": "Cuentas por cobrar", "tamano_muestra": 45}},
        },
    )
    assert r.status_code == 200
    _, usuario, _ = llm.pedidos[0]
    assert "detección aceptada bajo" in usuario
    assert "MUESTREO YA DISEÑADO (4.2)" in usuario


def test_un_monto_no_numerico_es_422(cliente_ia):
    contexto = {"materialidad": {"global": "mucho"}}
    assert (
        cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1, "contexto": contexto}).status_code
        == 422
    )


def test_montos_como_numero_json_tambien_valen():
    assert secciones(ContextoProyecto.model_validate({"materialidad": {"global": 1965925.82}}))[0][
        0
    ].endswith("Materialidad global: 1.965.926")
    assert Decimal("1") == Decimal(1)


# Desde 2026-09-30 puede haber varios muestreos en 4.2 (uno por población): el backend los manda en lista.
def test_varios_muestreos_entran_todos():
    bloques, _ = secciones(
        ContextoProyecto(
            muestreos=[
                {"cuenta_examinada": "Cuentas por cobrar", "tamano_muestra": 45},
                {"cuenta_examinada": "Inventarios", "tamano_muestra": 30},
            ]
        )
    )
    muestreo = next(b for b in bloques if b.startswith("MUESTREOS"))
    assert "Cuentas por cobrar" in muestreo
    assert "Inventarios" in muestreo
    assert "Tamaño de la muestra: 30" in muestreo


def test_los_asuntos_clave_entran_con_sus_tres_campos_y_buscan_por_su_titulo():
    contexto = ContextoProyecto.model_validate(
        {
            "asuntos_clave": [
                {
                    "titulo": "Reconocimiento de ingresos",
                    "practica_empresa": "Reconoce al facturar.",
                    "respuesta_auditor": "Prueba de corte.",
                },
                {"titulo": "Partes relacionadas"},
            ]
        }
    )
    [seccion], recortado = secciones(contexto)
    assert seccion.startswith("ASUNTOS CLAVE DE AUDITORÍA (5.1):")
    assert "- Reconocimiento de ingresos" in seccion
    assert "Lo que hace la empresa: Reconoce al facturar." in seccion
    assert "Lo que hará el auditor: Prueba de corte." in seccion
    assert "Lo que dice la norma" not in seccion
    assert recortado is False
    assert consultas(contexto) == [
        "Procedimientos de auditoría para Reconocimiento de ingresos; Partes relacionadas"
    ]
