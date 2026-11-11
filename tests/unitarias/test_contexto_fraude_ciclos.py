"""Lo que la IA lee desde el 2026-11-11: los factores de riesgo de fraude de la 4.3 (NIA 240), el
entendimiento de los ciclos de la 3.2 y tres apartados nuevos del perfil (NIA 250, entorno de TI y partes
relacionadas)."""

from app.contexto import MAX_FRAUDE, ContextoProyecto, consultas, secciones
from app.sugerencias import texto_del_perfil


def _contexto(**campos):
    return ContextoProyecto.model_validate(campos)


def test_los_factores_de_fraude_presentes_entran_con_su_grupo_observacion_y_conclusion():
    contexto = _contexto(
        fraude={
            "presentes": [
                {
                    "grupo": "Incentivos o presiones",
                    "factor": "La gerencia tiene presión de los bancos por cumplir metas de resultados.",
                    "observacion": "Préstamo con cláusula de utilidad mínima.",
                },
                {"grupo": "Oportunidades", "factor": "La entidad maneja montos importantes de efectivo."},
            ],
            "conclusion": "Riesgo de fraude moderado en ingresos.",
        }
    )
    [seccion], recortado = secciones(contexto)
    assert seccion.startswith("FACTORES DE RIESGO DE FRAUDE IDENTIFICADOS (NIA 240, 4.3):")
    assert "- [Incentivos o presiones] La gerencia tiene presión de los bancos" in seccion
    assert "  Observación del equipo: Préstamo con cláusula de utilidad mínima." in seccion
    assert "- [Oportunidades] La entidad maneja montos importantes de efectivo." in seccion
    assert "Conclusión del equipo: Riesgo de fraude moderado en ingresos." in seccion
    assert recortado is False


def test_con_factores_presentes_se_busca_tambien_por_fraude_en_las_normas():
    contexto = _contexto(
        fraude={"presentes": [{"grupo": "Oportunidades", "factor": "Efectivo fácil de sustraer."}]}
    )
    assert any(c.startswith("Riesgos de incorrección material debida a fraude") for c in consultas(contexto))
    assert consultas(_contexto(fraude={"presentes": [], "conclusion": "Sin factores."})) == []


def test_sin_factores_presentes_pero_con_conclusion_lo_dice():
    [seccion], _ = secciones(_contexto(fraude={"presentes": [], "conclusion": "No hay indicios."}))
    assert "El equipo no identificó factores de riesgo de fraude presentes." in seccion
    assert "Conclusión del equipo: No hay indicios." in seccion
    assert secciones(_contexto(fraude={"presentes": [], "conclusion": "  "}))[0] == []


def test_la_seccion_de_fraude_tiene_su_propio_tope():
    largo = [{"grupo": "Oportunidades", "factor": "x" * 400, "observacion": "y" * 400} for _ in range(5)]
    [seccion], recortado = secciones(_contexto(fraude={"presentes": largo}))
    assert recortado is True
    assert (
        len(seccion) <= len("FACTORES DE RIESGO DE FRAUDE IDENTIFICADOS (NIA 240, 4.3):\n") + MAX_FRAUDE + 4
    )


def test_el_entendimiento_de_cada_ciclo_entra_con_lo_que_tiene_escrito():
    contexto = _contexto(
        entendimiento_ciclos=[
            {
                "ciclo": "Ventas",
                "narrativa_proceso": "El vendedor factura y caja cobra.",
                "prueba_recorrido": None,
            },
            {"ciclo": "Compras", "narrativa_proceso": None, "prueba_recorrido": "Orden 4512 sin firma."},
            {"ciclo": "Nómina", "narrativa_proceso": " ", "prueba_recorrido": None},
        ]
    )
    [seccion], _ = secciones(contexto)
    assert seccion.startswith("ENTENDIMIENTO DE LOS CICLOS DE NEGOCIO (3.2):")
    assert "- Ventas\n  Cómo funciona: El vendedor factura y caja cobra." in seccion
    assert "- Compras\n  Prueba de recorrido: Orden 4512 sin firma." in seccion
    assert "Nómina" not in seccion


def test_el_perfil_suma_leyes_ti_y_partes_relacionadas():
    texto = texto_del_perfil(
        {
            "sector_economico": "Textil",
            "cumplimiento_leyes": "Un juicio laboral abierto.",
            "entorno_ti": "ERP local sin interfaz contable.",
            "partes_relacionadas": "Compras a una empresa del accionista mayoritario.",
        }
    )
    assert "Cumplimiento de leyes y regulaciones (NIA 250): Un juicio laboral abierto." in texto
    assert "Entorno de tecnología de la información: ERP local sin interfaz contable." in texto
    assert "Partes relacionadas: Compras a una empresa del accionista mayoritario." in texto
