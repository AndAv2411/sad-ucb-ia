import pytest

from app.errores import DocumentoNoProcesable
from app.extraccion import extraer_texto
from tests.conftest import docx_con, pdf_con


def test_extrae_el_texto_de_un_docx():
    texto = extraer_texto("nia.docx", docx_con("NIA 315", "El auditor identificara los riesgos."))
    assert "NIA 315" in texto
    assert "identificara los riesgos" in texto


def test_tambien_lee_las_tablas_del_docx():
    """Las normas y guías traen cuadros; su texto cuenta igual que el de los párrafos."""
    texto = extraer_texto(
        "guia.docx", docx_con("Titulo", tabla=[["Riesgo", "Respuesta"], ["Alto", "Confirmar"]])
    )
    assert "Confirmar" in texto


def test_extrae_el_texto_de_un_pdf():
    assert "riesgo de incorreccion material" in extraer_texto(
        "nia.pdf", pdf_con("riesgo de incorreccion material")
    )


def test_el_formato_se_decide_por_el_contenido_y_no_por_el_nombre():
    """Un PDF con extensión equivocada se lee igual: la firma del archivo manda."""
    assert "hola" in extraer_texto("mal_nombrado.docx", pdf_con("hola"))


def test_un_doc_de_word_97_se_rechaza_diciendo_como_convertirlo():
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("viejo.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 50)
    assert ex.value.estado == 415
    assert ".docx" in ex.value.detalle


def test_otro_formato_se_rechaza_con_415():
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("planilla.csv", b"a,b,c\n1,2,3\n")
    assert ex.value.estado == 415


def test_un_zip_que_no_es_word_se_rechaza_con_400():
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("hola.txt", "no soy un docx")
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("falso.docx", buffer.getvalue())
    assert ex.value.estado == 400


def test_un_pdf_danado_se_rechaza_con_400():
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("roto.pdf", b"%PDF-1.4\nesto no es un pdf")
    assert ex.value.estado in (400, 422)


def test_un_documento_sin_texto_se_rechaza_con_422():
    """El caso típico es un PDF escaneado: es un archivo válido, pero no hay nada que indexar."""
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("vacio.docx", docx_con("", "   "))
    assert ex.value.estado == 422
    assert "escaneado" in ex.value.detalle
