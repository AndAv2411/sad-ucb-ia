"""Asuntos clave de la 5.1 (B7c, 2026-10-08): la fuente, lo que dice la norma, los topes y el contrato."""

from app import asuntos
from app.asuntos import RiesgoEntrada, armar_prompt, consultas_de_busqueda, criterio_respaldado, depurar
from app.sugerencias import recuperar
from tests.conftest import EmbebedorFalso, RepositorioFalso, fragmento

GUIA = fragmento(
    3,
    None,
    titulo="Asuntos Clave de Auditoria",
    contenido="Fondo de comercio: el deterioro se evalúa anualmente según la NIC 36 y la NIIF-UE.",
)
NORMAS = [fragmento(1, "NIA 701", contenido="El auditor determinará los asuntos clave (NIA 701)."), GUIA]
RIESGOS = [
    RiesgoEntrada("Sobrevaloración del inventario obsoleto de ENTIDAD_01", "Inventarios", "ALTO"),
    RiesgoEntrada("Ingresos registrados fuera de periodo", "Ingresos", None),
]


def _a(**campos):
    base = {
        "titulo": "Valuación de inventarios",
        "practica_empresa": "ENTIDAD_01 no revisa la obsolescencia de sus productos al cierre.",
        "criterio_normativo": "El inventario se mide al menor entre el costo y el valor neto realizable.",
        "respuesta_auditor": "Se observará el recuento físico y se revisará la rotación de los productos.",
        "fuente": "F1",
        "justificacion": "Es el riesgo más alto de la matriz (riesgo).",
    }
    return base | campos


# --- Depurar -----------------------------------------------------------------------------------------------


def test_la_fuente_es_la_del_fragmento_y_la_guia_se_cita_por_su_nombre():
    [s] = depurar({"sugerencias": [_a(fuente="F2")]}, NORMAS, [], 3)
    assert s["fuente"] == "Asuntos Clave de Auditoria"
    [s] = depurar({"sugerencias": [_a(fuente="F1")]}, NORMAS, [], 3)
    assert s["fuente"] == "NIA 701"
    [s] = depurar({"sugerencias": [_a(fuente="F7")]}, NORMAS, [], 3)
    assert s["fuente"] is None


def test_lo_que_dice_la_norma_solo_con_normas_del_fragmento_citado():
    """Revisión del 2026-11-29: antes bastaba con que la norma apareciera en **cualquier** fragmento
    entregado, y un criterio de la NIC 36 podía salir citado con la NIA 701. Ahora tiene que estar en el
    fragmento que se cita."""
    nia_701, guia = NORMAS
    # La norma está en el fragmento citado (aunque sea la guía, que la menciona): se queda.
    assert criterio_respaldado("La NIC 36 exige evaluar el deterioro cada año.", [guia])
    assert criterio_respaldado("Según la NIA 701, se comunican al gobierno.", [nia_701])
    # Está en otro fragmento, no en el citado: vacío, lo escribe el estudiante.
    assert criterio_respaldado("La NIC 36 exige evaluar el deterioro cada año.", [nia_701]) is None
    # No está en ningún fragmento, o no se citó ninguno: vacío.
    assert (
        criterio_respaldado("La NIIF 15 exige reconocer el ingreso al transferir el control.", [guia]) is None
    )
    assert criterio_respaldado("La NC 3 pide reexpresar en moneda constante.", []) is None
    # Sin normas nombradas, la descripción general vale, también sin fuente.
    assert criterio_respaldado("El marco exige medir el inventario al menor valor.", [])
    assert criterio_respaldado("", [guia]) is None


def test_el_criterio_se_compara_con_la_fuente_que_cita_la_sugerencia():
    """El caso de la revisión, de punta a punta por `depurar`: «La NIC 36 exige…» con la fuente F1 (la NIA
    701), cuando la NIC 36 solo aparecía en F2. Antes se guardaba así y el estudiante veía un criterio
    contable citado con la NIA 701."""
    nic_36 = "La NIC 36 exige evaluar el deterioro del fondo de comercio cada año."
    [s] = depurar({"sugerencias": [_a(criterio_normativo=nic_36, fuente="F1")]}, NORMAS, [], 3)
    assert s["criterio_normativo"] is None
    assert s["fuente"] == "NIA 701"
    [s] = depurar({"sugerencias": [_a(criterio_normativo=nic_36, fuente="F2")]}, NORMAS, [], 3)
    assert s["criterio_normativo"] == nic_36
    # Fuente vacía y una norma nombrada: la regla del prompt («entonces no nombres normas»), ahora en el
    # código.
    [s] = depurar({"sugerencias": [_a(criterio_normativo=nic_36, fuente="")]}, NORMAS, [], 3)
    assert s["criterio_normativo"] is None
    # Si el modelo escribe la norma en vez de la etiqueta, cuenta el fragmento de esa norma.
    [s] = depurar(
        {
            "sugerencias": [
                _a(criterio_normativo="La NIA 701 pide describirlos en el informe.", fuente="NIA 701")
            ]
        },
        NORMAS,
        [],
        3,
    )
    assert s["criterio_normativo"] == "La NIA 701 pide describirlos en el informe."


def test_las_normas_solo_de_espana_dejan_el_campo_vacio():
    """La guía es de España: su PGC o el ICAC no rigen en Bolivia, aunque estén en el fragmento."""
    for texto in (
        "Según el PGC, el fondo de comercio se amortiza en diez años.",
        "La resolución del ICAC exige probar el deterioro.",
        "Las NIIF-UE piden evaluar el deterioro.",
        "La norma de registro y valoración 6.ª regula los inventarios.",
    ):
        assert criterio_respaldado(texto, NORMAS) is None, texto


def test_las_normas_se_reconocen_escritas_de_varias_formas():
    assert asuntos.normas_en("NIA-ES 701, NIC 2, NIIF-9, NC N° 3, NIA 315") == {
        "NIA 701",
        "NIC 2",
        "NIIF 9",
        "NC 3",
        "NIA 315",
    }


def test_no_repite_un_asunto_ya_registrado_ni_dos_veces_el_mismo():
    crudas = {
        "sugerencias": [
            _a(),
            _a(titulo="Valuación de los inventarios"),
            _a(titulo="Reconocimiento de ingresos"),
        ]
    }
    resultado = depurar(crudas, NORMAS, ["Valuacion del inventario"], 3)
    assert [s["titulo"] for s in resultado] == ["Reconocimiento de ingresos"]


def test_sin_titulo_se_descarta_y_respeta_el_maximo():
    crudas = {"sugerencias": [_a(titulo="  "), _a(), _a(titulo="Ingresos"), _a(titulo="Provisiones")]}
    assert [s["titulo"] for s in depurar(crudas, NORMAS, [], 2)] == ["Valuación de inventarios", "Ingresos"]


def test_los_campos_vacios_quedan_null_y_los_largos_se_recortan():
    [s] = depurar({"sugerencias": [_a(practica_empresa="  ", respuesta_auditor="x" * 4000)]}, NORMAS, [], 3)
    assert s["practica_empresa"] is None
    assert len(s["respuesta_auditor"]) == asuntos.MAX_CAMPO
    assert depurar({"sugerencias": "nada"}, NORMAS, [], 3) == []
    assert depurar({"sugerencias": ["texto", None]}, NORMAS, [], 3) == []


# --- Prompt y búsqueda -------------------------------------------------------------------------------------


def test_el_prompt_lleva_los_riesgos_con_su_nivel_los_existentes_y_las_etiquetas():
    prompt = armar_prompt("Sector económico: Bebidas", RIESGOS, NORMAS, ["Continuidad del negocio"], 3)
    assert "Sobrevaloración del inventario obsoleto de ENTIDAD_01 (Inventarios, nivel alto)" in prompt
    assert "- Ingresos registrados fuera de periodo (Ingresos)" in prompt
    assert "[F2 · Asuntos Clave de Auditoria]" in prompt
    assert "ASUNTOS CLAVE YA REGISTRADOS (no los repitas):\n- Continuidad del negocio" in prompt
    assert "en futuro" in prompt
    assert "fuente (la etiqueta del fragmento" in prompt


def test_sin_riesgos_ni_fragmentos_lo_dice():
    prompt = armar_prompt("", [], [], [], 3)
    assert "(sin datos)" in prompt
    assert "(todavía no hay riesgos registrados)" in prompt
    assert "fuente (déjala vacía" in prompt


def test_el_sistema_pide_los_terminos_de_bolivia():
    assert "estados financieros, no cuentas anuales" in asuntos.SISTEMA
    assert "PGC, ICAC" in asuntos.SISTEMA
    assert asuntos.sistema([]) == asuntos.SISTEMA_SIN_NORMAS


def test_se_busca_por_el_tema_y_por_los_riesgos_mas_altos():
    consultas = consultas_de_busqueda("Sector: Bebidas", RIESGOS, ["Riesgos en las cuentas Inventarios"])
    assert consultas[0] == asuntos.CONSULTA_BASE
    assert consultas[1].startswith("Asunto clave de auditoría: Sobrevaloración")
    assert "Riesgos en las cuentas Inventarios" in consultas
    assert consultas[-1] == "Sector: Bebidas"


class RepositorioPorConsulta(RepositorioFalso):
    """Cada búsqueda devuelve la lista de su consulta, en el orden en que se buscan."""

    def __init__(self, listas):
        super().__init__()
        self.listas = list(listas)

    def buscar_similares(self, vector, limite, excluir=()):
        return [f for f in self.listas.pop(0) if f.documento_id not in excluir][:limite]


def test_cada_consulta_trae_su_fragmento_aunque_la_general_quede_mas_cerca():
    """Medido el 2026-10-08: la consulta general trae párrafos de las NIA a 0,15 y el ejemplo de la guía
    para un riesgo queda a 0,27; en un ranking global, el ejemplo no entraba nunca."""
    texto = "x" * 100
    general = [fragmento(i, "NIA 330", contenido=texto, distancia=0.15 + i / 100) for i in range(1, 6)]
    ejemplo = fragmento(20, None, titulo="Asuntos Clave de Auditoria", contenido=texto, distancia=0.27)
    del_riesgo = [ejemplo, general[0]]
    elegidos = asuntos.recuperar_variado(
        RepositorioPorConsulta([general, del_riesgo]), EmbebedorFalso(), ["a", "b"], 2
    )
    assert [f.id for f in elegidos] == [1, 20]
    # Con más lugar, sigue por rondas y respeta el tope por fuente; el resultado va por cercanía.
    elegidos = asuntos.recuperar_variado(
        RepositorioPorConsulta([general, del_riesgo]), EmbebedorFalso(), ["a", "b"], 8
    )
    assert [f.id for f in elegidos] == [1, 2, 3, 20]
    # La de 4.3 y 5.3 no cambió: dos por norma, por cercanía global.
    repositorio = RepositorioFalso()
    repositorio.recuperables = general + [ejemplo]
    assert [f.id for f in recuperar(repositorio, EmbebedorFalso(), ["x"], 2)] == [1, 2]


def test_la_recuperacion_salta_encabezados_sueltos_y_lo_lejano():
    repositorio = RepositorioFalso()
    repositorio.recuperables = [
        fragmento(
            1, None, titulo="Asuntos Clave de Auditoria", contenido="La respuesta del auditor", distancia=0.1
        ),
        fragmento(2, "NIA 330", contenido="y" * 100, distancia=0.2),
        fragmento(3, "NIA 315", contenido="z" * 100, distancia=0.9),
    ]
    assert [f.id for f in asuntos.recuperar_variado(repositorio, EmbebedorFalso(), ["x"], 6)] == [2]


# --- El endpoint -------------------------------------------------------------------------------------------


def _pedir(cliente, **extra):
    cuerpo = {
        "proyecto_id": 3,
        "perfil_entidad": {"sector_economico": "Bebidas"},
        "riesgos": [
            {"descripcion": "Inventario obsoleto de ENTIDAD_01", "categoria": "Inventarios", "nivel": "ALTO"}
        ],
        "asuntos_existentes": ["Continuidad del negocio"],
    } | extra
    return cliente.post("/ia/sugerir-asuntos-clave", json=cuerpo)


def test_endpoint_devuelve_los_asuntos_depurados(cliente_ia, repositorio, llm):
    # Más largos que un encabezado suelto: los de `cliente_ia` («texto normativo») se saltarían.
    repositorio.recuperables = [fragmento(1, "NIA 315", contenido="Texto de la NIA 315. " * 5)]
    llm.respuesta = {"sugerencias": [_a(fuente="F1")]}
    r = _pedir(cliente_ia)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["sugerencias"][0]["titulo"] == "Valuación de inventarios"
    assert cuerpo["sugerencias"][0]["fuente"] == "NIA 315"
    assert cuerpo["respaldo"] == "NORMATIVO"
    assert "Inventario obsoleto de ENTIDAD_01" in cuerpo["prompt_usado"]
    sistema, _, esquema = llm.pedidos[0]
    assert sistema == asuntos.SISTEMA
    # La cantidad va fija en el esquema: sin ella, el modelo local devolvía uno solo la mitad de las veces.
    assert esquema["properties"]["sugerencias"]["minItems"] == 3
    assert esquema["properties"]["sugerencias"]["maxItems"] == 3
    assert "minItems" not in asuntos.ESQUEMA["properties"]["sugerencias"]


def test_endpoint_responde_sin_riesgos_y_sin_base(cliente_ia, repositorio, llm):
    repositorio.recuperables = []
    llm.respuesta = {"sugerencias": [_a(fuente="F1", criterio_normativo="La NIC 2 lo exige.")]}
    r = _pedir(cliente_ia, riesgos=[])
    assert r.status_code == 200
    s = r.json()["sugerencias"][0]
    assert r.json()["respaldo"] == "BASE_VACIA"
    assert s["fuente"] is None
    assert s["criterio_normativo"] is None
    assert llm.pedidos[0][0] == asuntos.SISTEMA_SIN_NORMAS


def test_endpoint_limita_el_maximo(cliente_ia):
    assert _pedir(cliente_ia, maximo=6).status_code == 422


def test_la_recuperacion_variada_respeta_los_documentos_excluidos():
    """2026-10-09: lo que el backend excluye no entra aunque sea lo más cercano de su consulta."""
    texto = "x" * 100
    excluido = fragmento(1, "NIA 330", contenido=texto, documento_id=9, distancia=0.1)
    otro = fragmento(2, "NIA 315", contenido=texto, documento_id=8, distancia=0.2)
    elegidos = asuntos.recuperar_variado(
        RepositorioPorConsulta([[excluido, otro]]), EmbebedorFalso(), ["a"], 2, excluir=[9]
    )
    assert [f.id for f in elegidos] == [2]


def test_quita_las_etiquetas_de_todos_los_campos_de_texto():
    [s] = depurar(
        {
            "sugerencias": [
                _a(
                    titulo="Inventarios (F1)",
                    practica_empresa="No revisa la obsolescencia (F2).",
                    respuesta_auditor="Observará el recuento [F1].",
                    justificacion="Es el riesgo más alto (F1, F2).",
                    fuente="F2",
                )
            ]
        },
        NORMAS,
        [],
        3,
    )
    assert s["titulo"] == "Inventarios"
    assert s["practica_empresa"] == "No revisa la obsolescencia."
    assert s["respuesta_auditor"] == "Observará el recuento."
    assert s["justificacion"] == "Es el riesgo más alto."
    assert s["fuente"] == "Asuntos Clave de Auditoria"
