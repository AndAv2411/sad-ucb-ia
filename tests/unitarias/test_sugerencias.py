"""Sugerencia de riesgos (4.3): lo que entra al modelo, lo que sale de él, y el contrato con el backend."""

import io

import pytest
from openpyxl import Workbook

from app.errores import DocumentoNoProcesable
from app.extraccion import extraer_texto
from app.llm import ProveedorNoDisponible
from app.sugerencias import (
    MAX_CARACTERES_CUESTIONARIOS,
    MAX_FRAGMENTOS_POR_NORMA,
    SISTEMA,
    SISTEMA_SIN_NORMAS,
    UMBRAL_DISTANCIA,
    Cuestionario,
    armar_prompt,
    citar,
    consultas_de_busqueda,
    depurar,
    recortar,
    recuperar,
    sin_etiquetas,
)
from tests.conftest import EmbebedorFalso, RepositorioFalso, fragmento

NORMAS = [fragmento(1, "NIA 315"), fragmento(2, "NIA 240")]


def _sugerencia(**campos):
    base = {
        "descripcion": "Ingresos registrados sin documento de respaldo",
        "categoria": "Ingresos",
        "impacto": 4,
        "probabilidad": 3,
        "referencia_nia": "NIA 240",
        "justificacion": "El cuestionario indica que no se concilian las ventas.",
        "justificacion_nivel": "Las ventas son la cuenta más grande y el control falla seguido.",
    }
    return base | campos


def xlsx_con(*filas):
    libro = Workbook()
    hoja = libro.active
    hoja.title = "Ventas"
    for fila in filas:
        hoja.append(list(fila))
    salida = io.BytesIO()
    libro.save(salida)
    return salida.getvalue()


# --- Lo que sale del modelo -------------------------------------------------------------------------------


def test_una_sugerencia_bien_formada_pasa_tal_cual():
    [s] = depurar({"sugerencias": [_sugerencia()]}, NORMAS, [], 5)
    assert s == {
        "descripcion": "Ingresos registrados sin documento de respaldo",
        "categoria": "Ingresos",
        "impacto": 4,
        "probabilidad": 3,
        "referencia_nia": "NIA 240",
        "justificacion": "El cuestionario indica que no se concilian las ventas.",
        "justificacion_nivel": "Las ventas son la cuenta más grande y el control falla seguido.",
    }


def test_la_justificacion_del_nivel_se_pide_y_viaja_aparte_de_la_del_riesgo():
    """Pedido del Dr. Mendoza (2026-10-01): justificar el nivel elegido, no solo de dónde sale el riesgo."""
    contexto = recortar("Sector: bebidas", [])
    assert "justificacion_nivel" in armar_prompt(contexto, NORMAS, [], 5)
    [sin] = depurar({"sugerencias": [_sugerencia(justificacion_nivel="  ")]}, NORMAS, [], 5)
    assert sin["justificacion_nivel"] is None
    [larga] = depurar({"sugerencias": [_sugerencia(justificacion_nivel="x" * 2000)]}, NORMAS, [], 5)
    assert len(larga["justificacion_nivel"]) == 600


# Con ciclos en el proyecto, la matriz de 4.3 se lee por ciclo (2026-09-30): la categoría vuelve escrita como
# el ciclo, para que el backend la encuentre por nombre, y una inventada queda vacía, sin crear otro ciclo.
def test_con_ciclos_la_categoria_queda_escrita_como_el_ciclo_del_proyecto():
    ciclos = ["Ventas e ingresos", "Nómina"]
    [a, b] = depurar(
        {
            "sugerencias": [
                _sugerencia(categoria="ventas e INGRESOS"),
                _sugerencia(descripcion="Sueldos pagados a personal inexistente", categoria="Tesorería"),
            ]
        },
        NORMAS,
        [],
        5,
        ciclos,
    )
    assert a["categoria"] == "Ventas e ingresos"
    assert b["categoria"] is None


def test_con_ciclos_el_prompt_pide_elegir_uno_de_la_lista():
    contexto = recortar("Sector: bebidas", [])
    con = armar_prompt(contexto, NORMAS, [], 5, None, ["Ventas e ingresos", "Nómina"])
    assert "copia exactamente uno de esta lista: Ventas e ingresos; Nómina" in con
    assert "Activo fijo" in armar_prompt(contexto, NORMAS, [], 5)
    assert "Activo fijo" not in con


def test_una_nia_que_no_se_le_entrego_al_modelo_no_se_cita():
    """La promesa de la tesis: la IA cita la norma que el estudiante puede abrir, no una que inventó."""
    [s] = depurar({"sugerencias": [_sugerencia(referencia_nia="NIA 570")]}, NORMAS, [], 5)
    assert s["referencia_nia"] is None


def test_la_cita_queda_en_la_norma_sin_el_parrafo_que_no_se_puede_comprobar():
    assert citar("NIA 315 (Revisada 2019), párrafo 12", NORMAS) == "NIA 315"
    assert citar("nia-240", NORMAS) == "NIA 240"
    assert citar("", NORMAS) is None


def test_un_documento_que_no_es_una_nia_se_cita_por_su_titulo():
    coso = fragmento(9, None, titulo="Marco COSO 2013")
    assert citar("Según el Marco COSO 2013, componente 3", [coso]) == "Marco COSO 2013"


def test_impacto_y_probabilidad_fuera_de_rango_se_acercan_al_borde():
    [s] = depurar({"sugerencias": [_sugerencia(impacto=9, probabilidad=0)]}, NORMAS, [], 5)
    assert (s["impacto"], s["probabilidad"]) == (5, 1)


def test_un_impacto_que_no_es_numero_queda_vacio_y_no_se_inventa():
    [s] = depurar({"sugerencias": [_sugerencia(impacto="alto", probabilidad=True)]}, NORMAS, [], 5)
    assert (s["impacto"], s["probabilidad"]) == (None, None)


def test_no_repite_un_riesgo_ya_registrado_aunque_cambien_tildes_y_mayusculas():
    existentes = ["INGRESOS registrados sin documento de respaldo."]
    assert depurar({"sugerencias": [_sugerencia()]}, NORMAS, existentes, 5) == []


def test_un_riesgo_repetido_con_otras_palabras_tambien_se_descarta():
    """Frases reales de llama3.1:8b en la prueba de punta a punta del 2026-09-28."""
    respuesta = {
        "sugerencias": [
            _sugerencia(
                descripcion="Saldos contables no confirmados con clientes, lo que puede afectar a la "
                "exactitud de las cuentas por cobrar."
            ),
            _sugerencia(
                descripcion="Confirmación de saldos contables con clientes no realizada, lo que puede "
                "afectar a la exactitud de las cuentas por cobrar."
            ),
        ]
    }
    assert len(depurar(respuesta, NORMAS, [], 5)) == 1


def test_dos_riesgos_distintos_con_la_misma_coletilla_se_conservan():
    respuesta = {
        "sugerencias": [
            _sugerencia(
                descripcion="Nota de crédito sin autorización, lo que puede afectar a la exactitud de las "
                "cuentas por cobrar y los ingresos."
            ),
            _sugerencia(
                descripcion="Corte de facturación no controlado al cierre, lo que puede afectar a la "
                "exactitud de las cuentas por cobrar y los ingresos."
            ),
        ]
    }
    assert len(depurar(respuesta, NORMAS, [], 5)) == 2


def test_no_repite_una_sugerencia_dentro_de_la_misma_respuesta():
    respuesta = {"sugerencias": [_sugerencia(), _sugerencia(categoria="Ventas")]}
    assert len(depurar(respuesta, NORMAS, [], 5)) == 1


def test_descarta_lo_que_no_tiene_descripcion_y_respeta_el_maximo():
    respuesta = {
        "sugerencias": [
            _sugerencia(descripcion="   "),
            "no es un objeto",
            *(_sugerencia(descripcion=d) for d in CUENTAS),
        ]
    }
    assert [s["descripcion"] for s in depurar(respuesta, NORMAS, [], 3)] == CUENTAS[:3]


CUENTAS = [
    "Inventarios sobrevaluados",
    "Ventas ficticias",
    "Provisiones omitidas",
    "Activos fijos inexistentes",
    "Préstamos bancarios ocultos",
    "Gastos anticipados",
]


def test_los_largos_caben_en_las_columnas_de_la_matriz():
    """riesgo.categoria es VARCHAR(60): una categoría más larga sería un 500 al aceptarla."""
    [s] = depurar({"sugerencias": [_sugerencia(categoria="x" * 200)]}, NORMAS, [], 5)
    assert len(s["categoria"]) == 60


def test_una_respuesta_sin_la_lista_no_es_un_error_sino_ninguna_sugerencia():
    assert depurar({"otra_cosa": 1}, NORMAS, [], 5) == []


# --- Lo que entra al modelo -------------------------------------------------------------------------------


def test_los_cuestionarios_se_reparten_el_presupuesto():
    largo = Cuestionario("Ventas", "a " * 10_000)
    corto = Cuestionario("Compras", "Sin conciliaciones mensuales.")
    contexto = recortar("", [largo, corto])
    assert contexto.recortado
    assert contexto.cuestionarios[1].texto == "Sin conciliaciones mensuales."
    assert contexto.cuestionarios[0].texto.endswith("[…]")
    total = sum(len(c.texto) for c in contexto.cuestionarios)
    assert total <= MAX_CARACTERES_CUESTIONARIOS + len(" […]")


def test_sin_recorte_no_se_avisa_que_hubo_recorte():
    assert not recortar("Sector: bebidas", [Cuestionario("Ventas", "corto")]).recortado


def test_el_cuestionario_conserva_una_pregunta_por_linea():
    contexto = recortar("", [Cuestionario("Ventas", "1. ¿Concilia?   |  No\n\n\n2. ¿Aprueba?\t| Sí")])
    assert contexto.cuestionarios[0].texto == "1. ¿Concilia? | No\n2. ¿Aprueba? | Sí"


def test_se_busca_por_trozos_y_siempre_tambien_por_el_tema():
    contexto = recortar("Sector: bebidas", [Cuestionario("Ventas", "palabra " * 200)])
    consultas = consultas_de_busqueda(contexto)
    assert "riesgos de incorrección material" in consultas[0]
    assert len(consultas) > 2
    assert all(len(c) <= 400 for c in consultas)


def test_una_misma_norma_no_se_lleva_todos_los_lugares():
    repositorio = RepositorioFalso()
    repositorio.recuperables = [fragmento(i, "NIA 315", distancia=0.1 + i / 100) for i in range(5)] + [
        fragmento(10, "NIA 240", distancia=0.5)
    ]
    elegidos = recuperar(repositorio, EmbebedorFalso(), ["consulta"], top_k=5)
    referencias = [f.nia_referencia for f in elegidos]
    assert referencias.count("NIA 315") == MAX_FRAGMENTOS_POR_NORMA
    assert "NIA 240" in referencias


def test_lo_que_queda_mas_alla_del_umbral_no_se_entrega():
    repositorio = RepositorioFalso()
    repositorio.recuperables = [
        fragmento(1, "NIA 315", distancia=0.2),
        fragmento(2, "NIA 330", distancia=UMBRAL_DISTANCIA),
        fragmento(3, "NIA 500", distancia=UMBRAL_DISTANCIA + 0.01),
    ]
    elegidos = recuperar(repositorio, EmbebedorFalso(), ["consulta"], top_k=5)
    assert [f.id for f in elegidos] == [1, 2]


def test_sin_fragmentos_el_prompt_lo_dice_y_no_pide_citas():
    contexto = recortar("Sector económico: Bebidas", [])
    prompt = armar_prompt(contexto, [], [], 5)
    assert "(no hay: fundamenta cada riesgo en los datos del proyecto)" in prompt
    assert "fuente (déjala vacía" in prompt
    assert "como F1" not in prompt


def test_la_cita_reconoce_el_titulo_con_guiones_bajos():
    titulado = [fragmento(1, None, titulo="NIA_ES_320")]
    assert citar("Según la NIA 320, párrafo 10", titulado) == "NIA 320"


def test_un_fragmento_hallado_por_varias_consultas_entra_una_vez():
    repositorio = RepositorioFalso()
    repositorio.recuperables = [fragmento(1, "NIA 315"), fragmento(2, "NIA 240")]
    elegidos = recuperar(repositorio, EmbebedorFalso(), ["uno", "dos", "tres"], top_k=5)
    assert [f.id for f in elegidos] == [1, 2]


# --- El endpoint ------------------------------------------------------------------------------------------


def test_sugerir_devuelve_las_sugerencias_depuradas_y_lo_que_se_le_mando_al_modelo(cliente_ia, llm):
    llm.respuesta = {"sugerencias": [_sugerencia(referencia_nia="NIA 999")]}
    r = cliente_ia.post(
        "/ia/sugerir-riesgos",
        json={
            "proyecto_id": 7,
            "perfil_entidad": {"sector_economico": "Bebidas", "actividad_principal": "ENTIDAD_01 embotella"},
            "cuestionarios": [{"nombre": "Ventas", "texto": "¿Se confirman saldos? Nunca."}],
            "riesgos_existentes": ["Inventario sobrevaluado"],
        },
    )
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["sugerencias"][0]["referencia_nia"] is None
    assert [f["referencia"] for f in cuerpo["fragmentos"]] == ["NIA 315", "NIA 240"]
    assert cuerpo["modelo"] == "falso/modelo-de-prueba"
    assert cuerpo["contexto_recortado"] is False
    _, usuario, _ = llm.pedidos[0]
    for esperado in (
        "ENTIDAD_01 embotella",
        "¿Se confirman saldos? Nunca.",
        "[F2 · NIA 240]",
        "Inventario sobrevaluado",
    ):
        assert esperado in usuario
    assert usuario in cuerpo["prompt_usado"]


def test_con_la_base_vacia_responde_igual_sin_normas_y_sin_buscar(cliente_ia, repositorio, embebedor, llm):
    """Hasta el 2026-10-08 era un 409 y la IA quedaba inutilizable sin documentos en el diccionario."""
    repositorio.recuperables = []
    llm.respuesta = {"sugerencias": [_sugerencia(referencia_nia="NIA 315")]}
    r = cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1})
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["respaldo"] == "BASE_VACIA"
    assert cuerpo["fragmentos"] == []
    # Una cita sin fragmentos se borra: no hay contra qué comprobarla.
    assert cuerpo["sugerencias"][0]["referencia_nia"] is None
    sistema, usuario, _ = llm.pedidos[0]
    assert sistema == SISTEMA_SIN_NORMAS
    assert "déjala vacía" in usuario
    assert cuerpo["prompt_usado"].startswith(SISTEMA_SIN_NORMAS)
    # Ni siquiera se buscó: con la base vacía no hay contra qué.
    assert getattr(repositorio, "busquedas", 0) == 0


def test_con_normas_el_respaldo_es_normativo_y_el_sistema_pide_citarlas(cliente_ia, llm):
    r = cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1})
    assert r.json()["respaldo"] == "NORMATIVO"
    assert llm.pedidos[0][0] == SISTEMA


def test_si_ningun_fragmento_tiene_que_ver_responde_sin_normas(cliente_ia, repositorio, llm):
    repositorio.recuperables = [
        fragmento(1, "NIA 315", distancia=0.8),
        fragmento(2, "NIA 240", distancia=0.9),
    ]
    r = cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1})
    assert r.status_code == 200
    assert r.json()["respaldo"] == "SIN_FRAGMENTOS_RELEVANTES"
    assert r.json()["fragmentos"] == []
    assert llm.pedidos[0][0] == SISTEMA_SIN_NORMAS


def test_si_el_modelo_no_responde_es_503(cliente_ia, llm):
    llm.error = ProveedorNoDisponible("Ollama caído")
    assert cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1}).status_code == 503


def test_sin_modelo_de_lenguaje_configurado_es_503(cliente, repositorio):
    repositorio.recuperables = NORMAS
    assert cliente.post("/ia/sugerir-riesgos", json={"proyecto_id": 1}).status_code == 503


def test_un_maximo_fuera_de_rango_es_422(cliente_ia):
    assert cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1, "maximo": 50}).status_code == 422


# --- Extracción de los cuestionarios ----------------------------------------------------------------------


def test_un_cuestionario_en_excel_se_lee_fila_por_fila():
    contenido = xlsx_con(["Pregunta", "Respuesta"], ["¿Se confirman saldos?", "No"], [None, None])
    assert extraer_texto("cuestionario.xlsx", contenido, admite_excel=True) == (
        "[Ventas]\nPregunta | Respuesta\n¿Se confirman saldos? | No"
    )


def test_la_base_de_conocimientos_sigue_sin_aceptar_excel():
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("norma.xlsx", xlsx_con(["a"]))
    assert ex.value.estado == 415


def test_extraer_texto_por_http(cliente):
    contenido = xlsx_con(["¿Existe segregación?", "No"])
    r = cliente.post(
        "/ia/extraer-texto", files={"archivo": ("c.xlsx", contenido, "application/octet-stream")}
    )
    assert r.status_code == 200
    assert "¿Existe segregación? | No" in r.json()["texto"]


def test_extraer_una_imagen_es_415_con_un_motivo_legible(cliente):
    r = cliente.post("/ia/extraer-texto", files={"archivo": ("foto.png", b"\x89PNG\r\n\x1a\n", "image/png")})
    assert r.status_code == 415
    assert "Excel" in r.json()["detail"]


# --- La fuente por etiqueta (2026-10-08) ---------------------------------------------------------------


def test_la_fuente_es_la_etiqueta_del_fragmento_traducida():
    from app.sugerencias import citar_fuente

    guia = fragmento(3, None, titulo="Asuntos Clave de Auditoria")
    fragmentos = [fragmento(1, "NIA 315"), guia]
    assert citar_fuente("F1", fragmentos) == "NIA 315"
    # Una guía se cita por su nombre en el diccionario, aunque su texto hable de la NIA 701.
    assert citar_fuente("F2", fragmentos) == "Asuntos Clave de Auditoria"
    assert citar_fuente("[F2 · Asuntos Clave de Auditoria]", fragmentos) == "Asuntos Clave de Auditoria"
    assert citar_fuente("f 1", fragmentos) == "NIA 315"
    # Una etiqueta que no se entregó no se inventa.
    assert citar_fuente("F9", fragmentos) is None
    # Si escribe la norma en vez de la etiqueta, se valida como antes: solo si es la de un fragmento.
    assert citar_fuente("NIA 315, párrafo 12", fragmentos) == "NIA 315"
    assert citar_fuente("NIA 701", fragmentos) is None
    assert citar_fuente("", fragmentos) is None


def test_el_prompt_rotula_cada_fragmento_con_su_etiqueta_y_su_fuente():
    contexto = recortar("Sector económico: Bebidas", [])
    guia = fragmento(3, None, titulo="Asuntos Clave de Auditoria", contenido="Ejemplo de asunto clave")
    prompt = armar_prompt(contexto, [fragmento(1, "NIA 315", contenido="Texto de la 315"), guia], [], 5)
    assert "[F1 · NIA 315] Texto de la 315" in prompt
    assert "[F2 · Asuntos Clave de Auditoria] Ejemplo de asunto clave" in prompt
    assert "fuente (la etiqueta del fragmento" in prompt


def test_los_documentos_excluidos_no_se_consultan(cliente_ia, repositorio, llm):
    """2026-10-09: el administrador limita un documento a ciertos usos de la IA (la guía de asuntos clave,
    solo a la 5.1), y el backend manda en las demás sugerencias los documentos que no se consultan."""
    repositorio.recuperables = [
        fragmento(1, "NIA 315", documento_id=10),
        fragmento(2, None, titulo="Asuntos Clave de Auditoria", documento_id=20),
    ]
    llm.respuesta = {"sugerencias": [_sugerencia()]}
    r = cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1, "excluir_documentos": [20]})
    assert r.status_code == 200
    assert [f["referencia"] for f in r.json()["fragmentos"]] == ["NIA 315"]
    assert repositorio.excluidos == [20]
    assert "Asuntos Clave de Auditoria" not in llm.pedidos[0][1]


def test_si_todo_esta_excluido_responde_como_sin_base_y_sin_buscar(cliente_ia, repositorio, llm):
    repositorio.recuperables = [fragmento(2, None, titulo="Asuntos Clave de Auditoria", documento_id=20)]
    llm.respuesta = {"sugerencias": [_sugerencia()]}
    r = cliente_ia.post("/ia/sugerir-riesgos", json={"proyecto_id": 1, "excluir_documentos": [20]})
    assert r.json()["respaldo"] == "BASE_VACIA"
    assert getattr(repositorio, "busquedas", 0) == 0


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("La facturación (F4) sugiere un riesgo alto.", "La facturación sugiere un riesgo alto."),
        ("Falta conciliar [F1, F2].", "Falta conciliar."),
        ("Falta conciliar (F1 y F2).", "Falta conciliar."),
        ("Falta conciliar (fragmento F3).", "Falta conciliar."),
        ("Falta conciliar [F2 · NIA 315].", "Falta conciliar."),
        ("Hay que confirmar saldos, según F2.", "Hay que confirmar saldos."),
        ("Hay que confirmar saldos de acuerdo con el fragmento F2.", "Hay que confirmar saldos."),
        ("F2 exige confirmar saldos.", "La fuente citada exige confirmar saldos."),
        ("Es material. F2 exige confirmarlo.", "Es material. La fuente citada exige confirmarlo."),
        ("Como explica F3, el saldo es alto.", "Como explica la fuente citada, el saldo es alto."),
    ],
)
def test_quita_las_etiquetas_de_fragmentos(texto, esperado):
    assert sin_etiquetas(texto) == esperado


@pytest.mark.parametrize(
    "texto",
    [
        "La factura F-1001 no tiene respaldo.",
        "Según la NIA 315, el riesgo es alto.",
        "Las cuentas de la familia F no cambian.",
        "ENTIDAD_01 vendió a CLIENTE_001 en el F100 del proveedor.",
    ],
)
def test_no_toca_lo_que_no_es_una_etiqueta(texto):
    assert sin_etiquetas(texto) == texto


def test_las_etiquetas_de_riesgos_solo_se_quitan_si_se_piden():
    assert sin_etiquetas("Responde al riesgo (R1).") == "Responde al riesgo (R1)."
    assert sin_etiquetas("Responde al riesgo (R1).", "FR") == "Responde al riesgo."


def test_depurar_limpia_los_textos_y_conserva_la_fuente():
    salida = depurar(
        {
            "sugerencias": [
                {
                    "descripcion": "Ventas sin respaldo (F1)",
                    "categoria": "",
                    "impacto": 4,
                    "probabilidad": 3,
                    "fuente": "F1",
                    "justificacion": "Sale del perfil (F1).",
                    "justificacion_nivel": "El monto es alto (F1).",
                }
            ]
        },
        [fragmento(1, "NIA 315")],
        [],
        5,
    )
    assert salida[0]["descripcion"] == "Ventas sin respaldo"
    assert salida[0]["justificacion"] == "Sale del perfil."
    assert salida[0]["justificacion_nivel"] == "El monto es alto."
    assert salida[0]["referencia_nia"] == "NIA 315"
