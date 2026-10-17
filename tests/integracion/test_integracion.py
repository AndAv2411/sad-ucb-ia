"""Contra lo real: PostgreSQL con pgvector, el modelo de embeddings y Ollama. Se saltan si no están."""

import httpx
import psycopg
import pytest

from app.config import Configuracion
from app.embeddings import EmbebedorFastembed
from app.errores import DocumentoInexistente
from app.fragmentacion import Fragmento
from app.llm import crear_proveedor
from app.repositorio import RepositorioPostgres

CONFIG = Configuracion()


def _hay_base() -> bool:
    try:
        with psycopg.connect(CONFIG.database_url, connect_timeout=3) as c:
            c.execute("SELECT 1 FROM nia_fragmento LIMIT 1")
        return True
    except psycopg.Error:
        return False


def _hay_ollama() -> bool:
    try:
        return CONFIG.ollama_modelo in {
            m["name"] for m in httpx.get(f"{CONFIG.ollama_url}/api/tags", timeout=3).json()["models"]
        }
    except (httpx.HTTPError, KeyError, ValueError):
        return False


@pytest.fixture
def documento_de_prueba():
    """Un documento del diccionario creado para el test y borrado al final: el CASCADE borra sus
    fragmentos."""
    with psycopg.connect(CONFIG.database_url) as c:
        usuario = c.execute("SELECT id FROM usuario ORDER BY id LIMIT 1").fetchone()
        if usuario is None:
            pytest.skip("la base no tiene ningún usuario para ser autor del documento")
        documento_id = c.execute(
            "INSERT INTO diccionario_documento (categoria, nombre, url_storage, subido_por) "
            "VALUES ('DOCUMENTO', 'Prueba del servicio de IA', 'prueba://ia', %s) RETURNING id",
            (usuario[0],),
        ).fetchone()[0]
    yield documento_id
    with psycopg.connect(CONFIG.database_url) as c:
        c.execute("DELETE FROM diccionario_documento WHERE id = %s", (documento_id,))


def _vectores(n):
    return [[0.01 * (i + 1)] * 384 for i in range(n)]


@pytest.mark.integracion
@pytest.mark.skipif(not _hay_base(), reason="no hay PostgreSQL con el esquema del backend")
class TestRepositorioPostgres:
    def test_reemplaza_los_fragmentos_de_forma_atomica(self, documento_de_prueba):
        repo = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        tres = [Fragmento(f"fragmento {i}", "NIA 315") for i in range(3)]
        assert repo.reemplazar_fragmentos(documento_de_prueba, "Prueba", tres, _vectores(3)) == 3
        uno = [Fragmento("nuevo", "NIA 330")]
        assert repo.reemplazar_fragmentos(documento_de_prueba, "Prueba", uno, _vectores(1)) == 1
        with psycopg.connect(CONFIG.database_url) as c:
            filas = c.execute(
                "SELECT contenido, nia_referencia FROM nia_fragmento WHERE documento_id = %s",
                (documento_de_prueba,),
            ).fetchall()
        assert filas == [("nuevo", "NIA 330")]

    def test_si_la_reindexacion_falla_quedan_los_fragmentos_anteriores(self, documento_de_prueba):
        """La garantía del contrato: Spring conserva `fragmentos_ia` si falla, así que la base tiene que
        seguir teniendo exactamente esos fragmentos."""
        repo = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        repo.reemplazar_fragmentos(documento_de_prueba, "Prueba", [Fragmento("original", None)], _vectores(1))
        vector_invalido = [[0.1] * 10]  # dimensión equivocada: falla al insertar, después del DELETE
        with pytest.raises(psycopg.Error):
            repo.reemplazar_fragmentos(
                documento_de_prueba, "Prueba", [Fragmento("roto", None)], vector_invalido
            )
        with psycopg.connect(CONFIG.database_url) as c:
            contenidos = [
                f[0]
                for f in c.execute(
                    "SELECT contenido FROM nia_fragmento WHERE documento_id = %s", (documento_de_prueba,)
                ).fetchall()
            ]
        assert contenidos == ["original"]

    def test_un_documento_inexistente_se_reconoce(self):
        with pytest.raises(DocumentoInexistente):
            RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings).reemplazar_fragmentos(
                -1, "x", [Fragmento("x", None)], _vectores(1)
            )

    def test_eliminar_devuelve_cuantos_borro_y_es_idempotente(self, documento_de_prueba):
        repo = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        repo.reemplazar_fragmentos(
            documento_de_prueba, "P", [Fragmento("a", None), Fragmento("b", None)], _vectores(2)
        )
        assert repo.eliminar_fragmentos(documento_de_prueba) == 2
        assert repo.eliminar_fragmentos(documento_de_prueba) == 0

    def test_buscar_trae_primero_el_mas_cercano_por_coseno(self, documento_de_prueba):
        """Con vectores hechos a mano: el operador <=> es distancia coseno, así que el fragmento con la
        misma dirección que la consulta queda primero y a distancia ~0, aunque la base tenga otros."""
        repo = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        cerca = [1.0] * 192 + [0.0] * 192
        lejos = [0.0] * 192 + [1.0] * 192
        repo.reemplazar_fragmentos(
            documento_de_prueba,
            "P",
            [Fragmento("cerca", "NIA 999"), Fragmento("lejos", "NIA 998")],
            [cerca, lejos],
        )
        propios = [f for f in repo.buscar_similares(cerca, 1000) if f.documento_id == documento_de_prueba]
        assert [f.contenido for f in propios] == ["cerca", "lejos"]
        assert propios[0].distancia == pytest.approx(0, abs=1e-6)
        assert propios[0].nia_referencia == "NIA 999"
        assert repo.contar_fragmentos() >= 2

    def test_excluir_un_documento_no_deja_la_busqueda_corta(self, documento_de_prueba):
        """2026-10-09: el índice HNSW filtra después de buscar. Con 60 fragmentos de un documento excluido
        como los más cercanos (más que los 40 candidatos que da el índice por defecto), sin la búsqueda
        iterativa de pgvector la consulta volvía corta o vacía; con ella, trae los `limite` más cercanos de
        los demás, en orden."""
        repo = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        if repo.contar_fragmentos() < 5:
            pytest.skip("la base no tiene otros fragmentos para comparar")
        cerca = [1.0] * 192 + [0.0] * 192
        repo.reemplazar_fragmentos(
            documento_de_prueba, "P", [Fragmento(f"cerca {i}", None) for i in range(60)], [cerca] * 60
        )
        sin_excluir = repo.buscar_similares(cerca, 5)
        assert all(f.documento_id == documento_de_prueba for f in sin_excluir)
        con_excluir = repo.buscar_similares(cerca, 5, [documento_de_prueba])
        assert len(con_excluir) == 5
        assert all(f.documento_id != documento_de_prueba for f in con_excluir)
        assert [f.distancia for f in con_excluir] == sorted(f.distancia for f in con_excluir)
        assert repo.contar_fragmentos([documento_de_prueba]) == repo.contar_fragmentos() - 60

    def test_los_fragmentos_de_otro_modelo_no_se_buscan_ni_se_cuentan(self, documento_de_prueba):
        """V54 (2026-10-08): vectores de otro modelo de embeddings no son comparables, aunque tengan la misma
        dimensión. La búsqueda los ignora y el estado de la base los cuenta como desactualizados."""
        actual = RepositorioPostgres(CONFIG.database_url, CONFIG.modelo_embeddings)
        otro = RepositorioPostgres(CONFIG.database_url, "otro-modelo-de-prueba")
        antes = actual.estado_base()
        otro.reemplazar_fragmentos(
            documento_de_prueba, "P", [Fragmento("de otro modelo", None)], _vectores(1)
        )
        propios = [
            f for f in actual.buscar_similares(_vectores(1)[0], 1000) if f.documento_id == documento_de_prueba
        ]
        assert propios == []
        despues = actual.estado_base()
        assert despues.fragmentos == antes.fragmentos
        assert despues.desactualizados == antes.desactualizados + 1
        assert actual.contar_fragmentos() == despues.fragmentos


@pytest.mark.integracion
def test_el_modelo_de_embeddings_real_da_384_dimensiones_y_agrupa_por_significado():
    embebedor = EmbebedorFastembed(CONFIG.modelo_embeddings, CONFIG.dimension_embeddings)
    riesgo, riesgo_parafraseado, futbol = embebedor.embeber(
        [
            "El auditor debe valorar el riesgo de incorrección material.",
            "Hay que evaluar la posibilidad de errores significativos en los estados financieros.",
            "El partido de fútbol terminó empatado en el segundo tiempo.",
        ]
    )
    assert len(riesgo) == 384

    def coseno(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True)) / (
            sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5
        )

    # Lo que justifica elegir un modelo multilingüe: en español, dos formas de decir lo mismo quedan más
    # cerca entre sí que de un texto sin relación.
    assert coseno(riesgo, riesgo_parafraseado) > coseno(riesgo, futbol)


@pytest.mark.ollama
@pytest.mark.skipif(not _hay_ollama(), reason=f"Ollama no está corriendo con {CONFIG.ollama_modelo}")
def test_ollama_real_responde_json_que_cumple_el_esquema():
    esquema = {
        "type": "object",
        "properties": {"riesgo": {"type": "string"}, "impacto": {"type": "integer"}},
        "required": ["riesgo", "impacto"],
    }
    respuesta = crear_proveedor(CONFIG).generar_json(
        "Responde solo con JSON según el esquema.",
        "Nombra un riesgo de auditoría de cuentas por cobrar en pocas palabras e indica su impacto de 1 a 5.",
        esquema,
    )
    assert isinstance(respuesta["riesgo"], str) and respuesta["riesgo"]
    assert isinstance(respuesta["impacto"], int)
