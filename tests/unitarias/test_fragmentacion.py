import pytest

from app.fragmentacion import fragmentar, titulo_de

ORACION = (
    "El auditor identificará y valorará los riesgos de incorrección material en los estados financieros."
)


def _texto_largo(n=20):
    return " ".join([ORACION] * n)


def test_un_texto_corto_es_un_solo_fragmento():
    f = fragmentar(ORACION, "doc.pdf", 500, 100)
    assert len(f) == 1
    assert f[0].contenido == ORACION


def test_ningun_fragmento_supera_el_maximo():
    """Pasado el límite, el texto no influye en el vector: un fragmento más largo se indexaría a medias."""
    for f in fragmentar(_texto_largo(), "doc.pdf", 500, 100):
        assert len(f.contenido) <= 500


def test_se_corta_entre_oraciones_y_no_en_medio():
    for f in fragmentar(_texto_largo(), "doc.pdf", 500, 100):
        assert f.contenido.endswith(".")


def test_cada_fragmento_arrastra_el_final_del_anterior():
    """Con oraciones numeradas, para que el solapamiento sea comprobable. El siguiente fragmento empieza con
    una oración que ya estaba en el anterior, y contiene entera la última de él. Pueden ser una o varias: se
    arrastran todas las que quepan en el solapamiento."""
    oraciones = [f"Oración número {i} de la norma." for i in range(1, 30)]
    fragmentos = fragmentar(" ".join(oraciones), "doc.pdf", 150, 60)
    assert len(fragmentos) > 2
    for anterior, siguiente in zip(fragmentos, fragmentos[1:], strict=False):
        ultima = next(o for o in reversed(oraciones) if o in anterior.contenido)
        primera = next(o for o in oraciones if siguiente.contenido.startswith(o))
        assert primera in anterior.contenido, "el siguiente no retoma nada del anterior"
        assert ultima in siguiente.contenido, "la última oración del anterior se perdió en el corte"


def test_una_oracion_mas_larga_que_el_maximo_se_parte_por_palabras():
    larguisima = " ".join(["palabra"] * 200) + "."
    fragmentos = fragmentar(larguisima, "doc.pdf", 100, 20)
    assert all(len(f.contenido) <= 100 for f in fragmentos)
    assert all(not f.contenido.startswith("alabra") for f in fragmentos)


def test_no_quedan_fragmentos_vacios():
    assert all(
        f.contenido.strip() for f in fragmentar("\n\n\n" + _texto_largo(5) + "\n\n\n", "d.pdf", 200, 50)
    )


def test_los_saltos_de_linea_del_pdf_no_cortan_el_parrafo():
    f = fragmentar("El auditor\nidentificará los\nriesgos.", "doc.pdf", 500, 100)
    assert f[0].contenido == "El auditor identificará los riesgos."


def test_el_solapamiento_tiene_que_ser_menor_que_el_fragmento():
    with pytest.raises(ValueError):
        fragmentar(ORACION, "doc.pdf", 100, 100)


# --- La referencia NIA: es la cita que verá el estudiante ---


def test_la_referencia_sale_del_nombre_del_archivo():
    f = fragmentar(ORACION, "NIA 315 Revisada.pdf", 500, 100)
    assert f[0].nia_referencia == "NIA 315"


def test_un_fragmento_que_menciona_otra_norma_sigue_siendo_de_la_suya():
    """El error que esto evita: un párrafo de la NIA 315 que dice "véase la NIA 330" es texto de la 315, y
    citarlo como NIA 330 le mostraría al estudiante una fuente equivocada."""
    f = fragmentar("Para las respuestas, véase la NIA 330.", "NIA 315.pdf", 500, 100)
    assert f[0].nia_referencia == "NIA 315"


def test_en_un_compendio_manda_la_seccion_vigente():
    texto = (
        "NIA 315 Identificación y valoración de riesgos\n\n"
        + ORACION
        + "\n\nNIA 330 Respuestas del auditor\n\n"
        + "El auditor diseñará e implementará respuestas globales para los riesgos valorados."
    )
    fragmentos = fragmentar(texto, "NIAs vigentes 2026.pdf", 130, 20)
    ultimo = fragmentos[-1]
    assert "respuestas globales" in ultimo.contenido
    assert ultimo.nia_referencia == "NIA 330"
    assert fragmentos[0].nia_referencia == "NIA 315"


def test_una_mencion_no_hace_de_la_guia_una_norma():
    """2026-10-08: hasta ese día la primera NIA mencionada (o la más citada) etiquetaba el fragmento, y una
    guía de ejemplos quedaba entera como «NIA 701». Ahora la cita es el nombre del documento."""
    f = fragmentar("Según la NIA 240, se presume fraude en ingresos.", "guia de clase.docx", 500, 100)
    assert f[0].nia_referencia is None


def test_sin_ninguna_pista_la_referencia_queda_vacia():
    assert fragmentar(ORACION, "apuntes.docx", 500, 100)[0].nia_referencia is None


def test_reconoce_las_variantes_de_escritura():
    assert fragmentar(ORACION, "NIA-ES 500.docx", 500, 100)[0].nia_referencia == "NIA 500"


def test_el_nombre_en_el_diccionario_tambien_nombra_la_norma():
    f = fragmentar(ORACION, "documento_subido.pdf", 500, 100, titulo="NIA 230 Documentación de auditoría")
    assert f[0].nia_referencia == "NIA 230"
    assert (
        fragmentar(ORACION, "kam.pdf", 500, 100, titulo="Asuntos Clave de Auditoria")[0].nia_referencia
        is None
    )


def test_el_nombre_del_archivo_con_guiones_bajos_tambien_nombra_la_norma():
    """«NIA_ES_320.pdf» no se reconocía (2026-10-08): sus fragmentos quedaban con la NIA que más
    mencionaban."""
    texto = "Véase la NIA 200 sobre los objetivos globales del auditor."
    assert fragmentar(texto, "NIA_ES_320.pdf", 500, 100)[0].nia_referencia == "NIA 320"
    assert fragmentar(texto, "niaes-330.pdf", 500, 100)[0].nia_referencia == "NIA 330"
    # Una sigla que solo contiene las letras no cuenta: «MANIA 300» no es una norma.
    assert fragmentar("Texto sin normas.", "MANIA 300.pdf", 500, 100)[0].nia_referencia is None


def test_el_titulo_es_el_nombre_del_archivo_sin_extension():
    assert titulo_de("NIA 315 Revisada.pdf") == "NIA 315 Revisada"
    assert len(titulo_de("x" * 300 + ".pdf")) == 200
