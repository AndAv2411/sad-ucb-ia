"""Extracción del texto de un documento: PDF, Word .docx y, solo para los cuestionarios, Excel .xlsx."""

import io
import zipfile

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.errores import DocumentoNoProcesable

MIME_PDF = "application/pdf"
MIME_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

# El formato se decide por el contenido y no por el tipo MIME declarado, la misma lección que dejó la carga
# de Excel del muestreo: el navegador saca el MIME del registro de Windows y el mismo archivo llega con uno
# distinto según la máquina. Un .docx y un .xlsx son ZIP por dentro, y se distinguen por lo que contienen;
# un .doc o un .xls de Office 97-2003 es un documento OLE2.
FIRMA_PDF = b"%PDF"
FIRMA_ZIP = b"PK\x03\x04"
FIRMA_OLE2 = b"\xd0\xcf\x11\xe0"

# Un cuestionario en Excel puede traer hojas enteras de datos. Lo que el modelo de lenguaje llega a leer está
# acotado de todos modos (ver sugerencias.py); esto solo evita recorrer una planilla gigante.
MAX_FILAS_EXCEL = 2000


def extraer_texto(nombre_archivo: str, contenido: bytes, *, admite_excel: bool = False) -> str:
    """El texto del documento, o DocumentoNoProcesable con un motivo que el usuario pueda leer.

    `admite_excel` separa los dos usos: la base de conocimientos solo incorpora normas en PDF o Word (así lo
    ofrece el diccionario), pero un cuestionario de control interno se llena muy a menudo en Excel."""
    if contenido.startswith(FIRMA_PDF):
        texto = _texto_de_pdf(contenido)
    elif contenido.startswith(FIRMA_ZIP):
        texto = _texto_de_zip(contenido, admite_excel)
    elif contenido.startswith(FIRMA_OLE2):
        formato = "Word o Excel 97-2003 (.doc/.xls)" if admite_excel else "Word 97-2003 (.doc)"
        destino = ".docx o .xlsx" if admite_excel else ".docx"
        raise DocumentoNoProcesable(
            415,
            f"El documento es un {formato}. Ábrelo y guárdalo como {destino} para que la IA pueda leerlo.",
        )
    else:
        admitidos = "PDF, Word (.docx) o Excel (.xlsx)" if admite_excel else "PDF o Word (.docx)"
        raise DocumentoNoProcesable(415, f"La IA solo puede leer documentos {admitidos}.")

    if not texto.strip():
        raise DocumentoNoProcesable(
            422,
            "El documento no tiene texto extraíble (por ejemplo, un PDF escaneado como imagen). "
            "Usa una versión con texto seleccionable.",
        )
    return texto


def _texto_de_zip(contenido: bytes, admite_excel: bool) -> str:
    try:
        nombres = set(zipfile.ZipFile(io.BytesIO(contenido)).namelist())
    except zipfile.BadZipFile as ex:
        raise DocumentoNoProcesable(400, "El archivo está dañado o no se puede leer.") from ex
    if "xl/workbook.xml" in nombres:
        if not admite_excel:
            raise DocumentoNoProcesable(415, "La IA solo puede leer documentos PDF o Word (.docx).")
        return _texto_de_xlsx(contenido)
    return _texto_de_docx(contenido)


def _texto_de_pdf(contenido: bytes) -> str:
    try:
        lector = PdfReader(io.BytesIO(contenido))
        if lector.is_encrypted:
            raise DocumentoNoProcesable(422, "El PDF está protegido con contraseña. Súbelo sin protección.")
        return "\n\n".join(pagina.extract_text() or "" for pagina in lector.pages)
    except DocumentoNoProcesable:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as ex:
        raise DocumentoNoProcesable(400, "El PDF está dañado o no se puede leer.") from ex


def _texto_de_docx(contenido: bytes) -> str:
    try:
        documento = Document(io.BytesIO(contenido))
    except (zipfile.BadZipFile, KeyError, ValueError) as ex:
        # Un ZIP que no es un documento de Word: pasa la firma y muere adentro de python-docx.
        raise DocumentoNoProcesable(400, "El archivo no es un documento de Word (.docx) válido.") from ex

    partes = [parrafo.text for parrafo in documento.paragraphs]
    # Las normas y guías suelen traer cuadros; su texto también cuenta.
    for tabla in documento.tables:
        for fila in tabla.rows:
            partes.append(" | ".join(celda.text.strip() for celda in fila.cells if celda.text.strip()))
    return "\n\n".join(partes)


def _texto_de_xlsx(contenido: bytes) -> str:
    """Cada fila con contenido, como "celda | celda | celda". Un cuestionario típico es pregunta | sí/no |
    comentario, y así el modelo lee cada respuesta junto a su pregunta."""
    try:
        libro = load_workbook(io.BytesIO(contenido), read_only=True, data_only=True)
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as ex:
        raise DocumentoNoProcesable(400, "El archivo no es un Excel (.xlsx) válido.") from ex
    partes: list[str] = []
    try:
        for hoja in libro.worksheets:
            filas = []
            for i, fila in enumerate(hoja.iter_rows(values_only=True)):
                if i >= MAX_FILAS_EXCEL:
                    break
                celdas = [str(v).strip() for v in fila if v is not None and str(v).strip()]
                if celdas:
                    filas.append(" | ".join(celdas))
            if filas:
                partes.append(f"[{hoja.title}]\n" + "\n".join(filas))
    finally:
        libro.close()
    return "\n\n".join(partes)
