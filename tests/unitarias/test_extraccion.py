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


# ── Revisión del 2026-11-29: archivos que antes daban 500 o tumbaban el servicio
# ───────────────────────────────────── Un 500 de /ia/extraer-texto el backend lo toma como «IA no
# disponible»: un solo cuestionario así dejaba sin sugerencias de la 4.3 a todo su proyecto, sin decir qué
# archivo era. Un problema del documento tiene que ser 4xx.


def _zip_con_reemplazo(contenido: bytes, nombre: str, nuevo: bytes) -> bytes:
    """El mismo ZIP (un .docx o un .xlsx) con una de sus partes reemplazada."""
    import io
    import zipfile

    origen = zipfile.ZipFile(io.BytesIO(contenido))
    salida = io.BytesIO()
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for info in origen.infolist():
            z.writestr(info.filename, nuevo if info.filename == nombre else origen.read(info.filename))
    return salida.getvalue()


def _xlsx_con(*filas: list[str]) -> bytes:
    import io

    from openpyxl import Workbook

    libro = Workbook()
    for fila in filas:
        libro.active.append(fila)
    salida = io.BytesIO()
    libro.save(salida)
    return salida.getvalue()


def _pdf_cifrado(texto: str, *, usuario: str, algoritmo: str) -> bytes:
    import io

    from pypdf import PdfReader, PdfWriter

    escritor = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_con(texto))))
    escritor.encrypt(user_password=usuario, owner_password="propietario", algorithm=algoritmo)
    salida = io.BytesIO()
    escritor.write(salida)
    return salida.getvalue()


def test_un_docx_con_xml_roto_se_rechaza_con_400():
    roto = _zip_con_reemplazo(docx_con("Hola"), "word/document.xml", b"<w:document><w:body><w:p>")
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("roto.docx", roto)
    assert ex.value.estado == 400


def test_un_xlsx_con_una_hoja_rota_se_rechaza_con_400():
    roto = _zip_con_reemplazo(
        _xlsx_con(["Pregunta", "Sí"]), "xl/worksheets/sheet1.xml", b"<worksheet><sheetData><row>"
    )
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("roto.xlsx", roto, admite_excel=True)
    assert ex.value.estado == 400


@pytest.mark.parametrize("algoritmo", ["AES-256", "AES-128", "RC4-128"])
def test_un_pdf_con_solo_contrasena_de_propietario_se_lee(algoritmo):
    """Muchas normas publicadas vienen cifradas solo para restringir la impresión o la copia: se abren sin
    pedir nada, y la IA tiene que poder leerlas."""
    pdf = _pdf_cifrado("riesgo de incorreccion material", usuario="", algoritmo=algoritmo)
    assert "riesgo de incorreccion material" in extraer_texto("norma.pdf", pdf)


def test_un_pdf_que_pide_contrasena_para_abrirse_se_rechaza_con_422():
    """AES-256 es lo que usa Acrobat por defecto; antes daba 500 (faltaba `cryptography`)."""
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("privado.pdf", _pdf_cifrado("secreto", usuario="clave", algoritmo="AES-256"))
    assert ex.value.estado == 422
    assert "contraseña" in ex.value.detalle


def test_una_bomba_de_descompresion_se_rechaza_sin_abrirla(monkeypatch):
    """El tope de 25 MB es de los bytes comprimidos: un .docx de 189 KB llegó a 157 millones de caracteres. Lo
    que cuenta es lo que el archivo ocupa al abrirse, y se mira en el índice del ZIP antes de abrir nada."""
    import app.extraccion as extraccion

    monkeypatch.setattr(extraccion, "MAX_DESCOMPRIMIDO", 50_000)
    bomba = docx_con("a" * 200_000)  # se comprime a casi nada
    assert len(bomba) < 50_000
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("bomba.docx", bomba)
    assert ex.value.estado == 413


def test_un_documento_con_demasiado_texto_se_rechaza_con_413(monkeypatch):
    import app.extraccion as extraccion

    monkeypatch.setattr(extraccion, "MAX_CARACTERES", 1_000)
    with pytest.raises(DocumentoNoProcesable) as ex:
        extraer_texto("larga.pdf", pdf_con("x" * 2_000))
    assert ex.value.estado == 413
