"""Dobles de prueba y constructores de documentos en memoria."""

import io

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.config import Configuracion
from app.errores import DocumentoInexistente
from app.main import crear_app
from app.repositorio import EstadoBase, FragmentoRecuperado


def docx_con(*parrafos: str, tabla: list[list[str]] | None = None) -> bytes:
    documento = Document()
    for parrafo in parrafos:
        documento.add_paragraph(parrafo)
    if tabla:
        t = documento.add_table(rows=len(tabla), cols=len(tabla[0]))
        for i, fila in enumerate(tabla):
            for j, celda in enumerate(fila):
                t.cell(i, j).text = celda
    salida = io.BytesIO()
    documento.save(salida)
    return salida.getvalue()


def pdf_con(texto: str) -> bytes:
    """Un PDF mínimo pero válido, con una línea de texto extraíble y la tabla de referencias correcta."""
    texto = texto.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    flujo = f"BT /F1 12 Tf 72 720 Td ({texto}) Tj ET".encode("latin-1")
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(flujo)).encode() + b" >>\nstream\n" + flujo + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    salida = io.BytesIO()
    salida.write(b"%PDF-1.4\n")
    posiciones = []
    for n, cuerpo in enumerate(objetos, start=1):
        posiciones.append(salida.tell())
        salida.write(f"{n} 0 obj\n".encode() + cuerpo + b"\nendobj\n")
    inicio_xref = salida.tell()
    salida.write(f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode())
    for posicion in posiciones:
        salida.write(f"{posicion:010d} 00000 n \n".encode())
    salida.write(
        f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{inicio_xref}\n%%EOF\n".encode()
    )
    return salida.getvalue()


class EmbebedorFalso:
    """Vectores deterministas de la dimensión correcta, sin cargar ningún modelo."""

    dimension = 384

    def __init__(self):
        self.textos_recibidos: list[str] = []

    def embeber(self, textos):
        self.textos_recibidos.extend(textos)
        return [[float(len(t) % 7)] * self.dimension for t in textos]


class RepositorioFalso:
    def __init__(self, documentos_existentes=(1, 2, 3)):
        self.existentes = set(documentos_existentes)
        self.fragmentos: dict[int, list] = {}

    def reemplazar_fragmentos(self, documento_id, titulo, fragmentos, vectores):
        if documento_id not in self.existentes:
            raise DocumentoInexistente(documento_id)
        assert len(fragmentos) == len(vectores)
        self.fragmentos[documento_id] = [(titulo, f, v) for f, v in zip(fragmentos, vectores, strict=True)]
        return len(fragmentos)

    def eliminar_fragmentos(self, documento_id):
        return len(self.fragmentos.pop(documento_id, []))

    # Para la recuperación, los tests ponen a mano lo que "está indexado" en `recuperables`: una búsqueda
    # devuelve esos fragmentos en ese orden, sin mirar el vector.
    recuperables: list[FragmentoRecuperado] = []

    def buscar_similares(self, vector, limite, excluir=()):
        self.busquedas = getattr(self, "busquedas", 0) + 1
        self.excluidos = list(excluir)
        return [f for f in self.recuperables if f.documento_id not in excluir][:limite]

    def contar_fragmentos(self, excluir=()):
        return len([f for f in self.recuperables if f.documento_id not in excluir]) + sum(
            len(v) for d, v in self.fragmentos.items() if d not in excluir
        )

    desactualizados = 0

    def estado_base(self):
        documentos = {f.documento_id for f in self.recuperables} | set(self.fragmentos)
        return EstadoBase(len(documentos), self.contar_fragmentos(), self.desactualizados)


def fragmento(id, referencia, contenido="texto normativo", documento_id=None, distancia=0.3, titulo=None):
    return FragmentoRecuperado(
        id=id,
        documento_id=documento_id or id,
        titulo=titulo or referencia,
        contenido=contenido,
        nia_referencia=referencia,
        distancia=distancia,
    )


class LlmFalso:
    """Responde lo que el test le indique y guarda lo que se le pidió."""

    nombre = "falso"
    modelo = "modelo-de-prueba"

    def __init__(self, respuesta=None, error=None):
        self.respuesta = respuesta if respuesta is not None else {"sugerencias": []}
        self.error = error
        self.pedidos: list[tuple[str, str, dict]] = []

    def generar_json(self, sistema, usuario, esquema):
        self.pedidos.append((sistema, usuario, esquema))
        if self.error:
            raise self.error
        return self.respuesta

    def precargar(self):
        pass

    def estado(self):
        return {"proveedor": self.nombre, "modelo": self.modelo, "disponible": True}


@pytest.fixture
def repositorio():
    return RepositorioFalso()


@pytest.fixture
def llm():
    return LlmFalso()


@pytest.fixture
def cliente_ia(repositorio, embebedor, llm):
    """Con modelo de lenguaje (falso) y una base de conocimientos con dos normas."""
    repositorio.recuperables = [fragmento(1, "NIA 315"), fragmento(2, "NIA 240")]
    app = crear_app(Configuracion(), embebedor=embebedor, repositorio=repositorio, proveedor_llm=llm)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def embebedor():
    return EmbebedorFalso()


@pytest.fixture
def cliente(repositorio, embebedor):
    app = crear_app(Configuracion(), embebedor=embebedor, repositorio=repositorio, usar_llm=False)
    with TestClient(app) as c:
        yield c
