"""El contrato con el backend: lo que espera `HttpIaClient` en Spring."""

from tests.conftest import docx_con, pdf_con

MIME_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXTO = " ".join(["El auditor identificará y valorará los riesgos de incorrección material."] * 30)


def _subir(cliente, documento_id, contenido, nombre="NIA 315.docx", mime=MIME_DOCX):
    return cliente.post(f"/ia/documentos/{documento_id}", files={"archivo": (nombre, contenido, mime)})


def test_indexar_devuelve_cuantos_fragmentos_quedaron(cliente, repositorio):
    r = _subir(cliente, 1, docx_con(TEXTO))
    assert r.status_code == 200
    assert r.json() == {"fragmentos": len(repositorio.fragmentos[1])}
    assert r.json()["fragmentos"] > 1


def test_los_fragmentos_se_guardan_con_su_titulo_y_su_referencia(cliente, repositorio):
    _subir(cliente, 1, docx_con(TEXTO), nombre="NIA 315 Revisada.docx")
    titulo, fragmento, vector = repositorio.fragmentos[1][0]
    assert titulo == "NIA 315 Revisada"
    assert fragmento.nia_referencia == "NIA 315"
    assert len(vector) == 384


def test_reindexar_reemplaza_y_no_acumula(cliente, repositorio):
    _subir(cliente, 1, docx_con(TEXTO))
    r = _subir(cliente, 1, docx_con("Un solo párrafo corto."))
    assert r.json() == {"fragmentos": 1}
    assert len(repositorio.fragmentos[1]) == 1


def test_acepta_un_pdf_aunque_el_navegador_declare_otro_tipo(cliente):
    r = _subir(
        cliente,
        2,
        pdf_con("riesgo de incorreccion material"),
        nombre="n.pdf",
        mime="application/octet-stream",
    )
    assert r.status_code == 200


def test_un_problema_del_documento_llega_como_detail_que_el_usuario_puede_leer(cliente):
    """Spring muestra el "detail" de un 400/413/415/422 como "Documento no procesable"."""
    r = _subir(cliente, 1, docx_con("", " "))
    assert r.status_code == 422
    assert "texto extraíble" in r.json()["detail"]


def test_un_formato_no_admitido_es_415(cliente):
    r = _subir(cliente, 1, b"a,b\n1,2\n", nombre="p.csv", mime="text/csv")
    assert r.status_code == 415


def test_un_documento_demasiado_grande_es_413(cliente, repositorio):
    cliente.app.state.config.max_tamano_bytes = 1000
    r = _subir(cliente, 1, docx_con(TEXTO))
    assert r.status_code == 413
    assert 1 not in repositorio.fragmentos


def test_un_documento_inexistente_no_es_un_error_del_usuario(cliente):
    """404 queda fuera de los códigos "del documento": Spring lo trata como IA no disponible, que es lo
    correcto, porque el usuario no tiene nada que corregir."""
    r = _subir(cliente, 999, docx_con(TEXTO))
    assert r.status_code == 404


def test_retirar_devuelve_cuantos_se_eliminaron(cliente):
    indexados = _subir(cliente, 1, docx_con(TEXTO)).json()["fragmentos"]
    r = cliente.delete("/ia/documentos/1")
    assert r.status_code == 200
    assert r.json() == {"eliminados": indexados}


def test_retirar_es_idempotente(cliente):
    assert cliente.delete("/ia/documentos/3").json() == {"eliminados": 0}
    assert cliente.delete("/ia/documentos/3").json() == {"eliminados": 0}


def test_la_salud_responde_aunque_no_haya_modelo_de_lenguaje(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"
    assert r.json()["embeddings"]["dimension"] == 384
    assert r.json()["llm"]["disponible"] is False


def test_el_estado_de_la_base_cuenta_documentos_fragmentos_y_desactualizados(cliente, repositorio):
    cliente.post("/ia/documentos/1", files={"archivo": ("NIA 315.docx", docx_con("Texto de la norma."))})
    repositorio.desactualizados = 4
    cuerpo = cliente.get("/ia/base").json()
    assert cuerpo["documentos"] == 1
    assert cuerpo["fragmentos"] == 1
    assert cuerpo["desactualizados"] == 4
    assert cuerpo["modelo_embeddings"].endswith("MiniLM-L12-v2")


def test_el_titulo_del_diccionario_es_el_de_los_fragmentos(cliente, repositorio):
    """2026-10-08: el backend manda el nombre que el documento tiene en el diccionario: es la cita de una
    guía."""
    r = cliente.post(
        "/ia/documentos/1",
        files={"archivo": ("CCAANEXO_KAM.docx", docx_con("Ejemplos de asuntos clave de la NIA 701."))},
        data={"titulo": "Asuntos Clave de Auditoria"},
    )
    assert r.status_code == 200
    titulo, fragmento, _ = repositorio.fragmentos[1][0]
    assert titulo == "Asuntos Clave de Auditoria"
    assert fragmento.nia_referencia is None
