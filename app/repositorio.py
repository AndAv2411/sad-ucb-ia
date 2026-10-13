"""Acceso a nia_fragmento. Este servicio es el único que inserta y borra fragmentos (HANDOFF.md §7)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import psycopg
from pgvector.psycopg import register_vector

from app.errores import DocumentoInexistente
from app.fragmentacion import Fragmento


@dataclass(frozen=True)
class FragmentoRecuperado:
    """Un fragmento de la base de conocimientos devuelto por una búsqueda por similitud."""

    id: int
    documento_id: int
    titulo: str | None
    contenido: str
    nia_referencia: str | None
    distancia: float  # distancia coseno: 0 es idéntico, 2 es opuesto


@dataclass(frozen=True)
class EstadoBase:
    """Lo que hay en la base de conocimientos, para el administrador (2026-10-08).

    `desactualizados` son los fragmentos de otro modelo de embeddings: sus vectores no se comparan con los del
    modelo actual, así que la búsqueda los ignora hasta que se reindexen."""

    documentos: int
    fragmentos: int
    desactualizados: int


class Repositorio(Protocol):
    def reemplazar_fragmentos(
        self, documento_id: int, titulo: str, fragmentos: list[Fragmento], vectores: list[list[float]]
    ) -> int: ...

    def eliminar_fragmentos(self, documento_id: int) -> int: ...

    def buscar_similares(
        self, vector: list[float], limite: int, excluir: Sequence[int] = ()
    ) -> list[FragmentoRecuperado]: ...

    def contar_fragmentos(self, excluir: Sequence[int] = ()) -> int: ...

    def estado_base(self) -> EstadoBase: ...


class RepositorioPostgres:
    """Cada fragmento guarda el modelo de embeddings que hizo su vector (V54, 2026-10-08), y la búsqueda y el
    conteo miran solo los del modelo actual. Sin esto, cambiar de modelo con la misma dimensión —al desplegar,
    por ejemplo— dejaba la búsqueda comparando vectores incomparables, sin ningún error: devolvía cualquier
    cosa."""

    def __init__(self, database_url: str, modelo_embeddings: str):
        self._database_url = database_url
        self._modelo = modelo_embeddings

    def _conectar(self) -> psycopg.Connection:
        conexion = psycopg.connect(self._database_url)
        register_vector(conexion)
        return conexion

    def reemplazar_fragmentos(
        self, documento_id: int, titulo: str, fragmentos: list[Fragmento], vectores: list[list[float]]
    ) -> int:
        """Reemplazo **atómico**: se borran los fragmentos anteriores del documento y se insertan los nuevos
        en una sola transacción. Si algo falla, quedan los anteriores intactos, y Spring conserva su conteo
        (fragmentos_ia): la base de conocimientos nunca queda a medio reindexar."""
        if len(fragmentos) != len(vectores):
            raise ValueError("cada fragmento necesita su vector")
        filas = [
            (documento_id, titulo, f.contenido, v, f.nia_referencia, self._modelo)
            for f, v in zip(fragmentos, vectores, strict=True)
        ]
        try:
            with self._conectar() as conexion, conexion.transaction(), conexion.cursor() as cursor:
                cursor.execute("DELETE FROM nia_fragmento WHERE documento_id = %s", (documento_id,))
                cursor.executemany(
                    "INSERT INTO nia_fragmento "
                    "(documento_id, titulo, contenido, embedding, nia_referencia, modelo_embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    filas,
                )
        except psycopg.errors.ForeignKeyViolation as ex:
            raise DocumentoInexistente(documento_id) from ex
        return len(filas)

    def eliminar_fragmentos(self, documento_id: int) -> int:
        """Idempotente: retirar un documento que no tenía fragmentos no es un error, devuelve 0."""
        with self._conectar() as conexion, conexion.cursor() as cursor:
            cursor.execute("DELETE FROM nia_fragmento WHERE documento_id = %s", (documento_id,))
            return cursor.rowcount

    def buscar_similares(
        self, vector: list[float], limite: int, excluir: Sequence[int] = ()
    ) -> list[FragmentoRecuperado]:
        """Los `limite` fragmentos más cercanos por distancia coseno (`<=>`), que es la que indexa
        idx_nia_fragmento_embedding (HNSW, vector_cosine_ops): con otro operador la consulta no usaría el
        índice y recorrería la tabla entera.

        `excluir` (2026-10-09): documentos que no se consultan en esta sugerencia (el backend decide cuáles,
        por el uso que el administrador les dio). El índice HNSW filtra **después** de buscar: devuelve sus
        candidatos y recién ahí se descartan los excluidos, así que si los más cercanos eran de un documento
        excluido podían quedar menos de `limite`, o ninguno. Con la búsqueda iterativa de pgvector (0.8) el
        índice sigue buscando hasta completarlos; `relaxed_order` puede devolverlos un poco desordenados, y se
        reordenan acá."""
        if not excluir:
            with self._conectar() as conexion, conexion.cursor() as cursor:
                cursor.execute(
                    "SELECT id, documento_id, titulo, contenido, nia_referencia, "
                    "embedding <=> %s::vector AS d FROM nia_fragmento WHERE modelo_embedding = %s "
                    "ORDER BY embedding <=> %s::vector LIMIT %s",
                    (vector, self._modelo, vector, limite),
                )
                return [FragmentoRecuperado(*fila) for fila in cursor.fetchall()]
        with self._conectar() as conexion, conexion.transaction(), conexion.cursor() as cursor:
            cursor.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            cursor.execute(
                "SELECT id, documento_id, titulo, contenido, nia_referencia, embedding <=> %s::vector AS d "
                "FROM nia_fragmento WHERE modelo_embedding = %s AND NOT (documento_id = ANY(%s)) "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (vector, self._modelo, list(excluir), vector, limite),
            )
            filas = [FragmentoRecuperado(*fila) for fila in cursor.fetchall()]
        return sorted(filas, key=lambda f: f.distancia)

    def contar_fragmentos(self, excluir: Sequence[int] = ()) -> int:
        """Solo los que la búsqueda puede usar: los del modelo actual, sin los documentos excluidos."""
        with self._conectar() as conexion, conexion.cursor() as cursor:
            cursor.execute(
                "SELECT count(*) FROM nia_fragmento "
                "WHERE modelo_embedding = %s AND NOT (documento_id = ANY(%s))",
                (self._modelo, list(excluir)),
            )
            return cursor.fetchone()[0]

    def estado_base(self) -> EstadoBase:
        with self._conectar() as conexion, conexion.cursor() as cursor:
            cursor.execute(
                "SELECT count(DISTINCT documento_id) FILTER (WHERE modelo_embedding = %s), "
                "count(*) FILTER (WHERE modelo_embedding = %s), "
                "count(*) FILTER (WHERE modelo_embedding IS DISTINCT FROM %s) FROM nia_fragmento",
                (self._modelo, self._modelo, self._modelo),
            )
            documentos, fragmentos, desactualizados = cursor.fetchone()
            return EstadoBase(documentos, fragmentos, desactualizados)
