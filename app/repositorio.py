"""Acceso a nia_fragmento. Este servicio es el único que inserta y borra fragmentos (HANDOFF.md §7)."""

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


class Repositorio(Protocol):
    def reemplazar_fragmentos(
        self, documento_id: int, titulo: str, fragmentos: list[Fragmento], vectores: list[list[float]]
    ) -> int: ...

    def eliminar_fragmentos(self, documento_id: int) -> int: ...

    def buscar_similares(self, vector: list[float], limite: int) -> list[FragmentoRecuperado]: ...

    def contar_fragmentos(self) -> int: ...


class RepositorioPostgres:
    def __init__(self, database_url: str):
        self._database_url = database_url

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
            (documento_id, titulo, f.contenido, v, f.nia_referencia)
            for f, v in zip(fragmentos, vectores, strict=True)
        ]
        try:
            with self._conectar() as conexion, conexion.transaction(), conexion.cursor() as cursor:
                cursor.execute("DELETE FROM nia_fragmento WHERE documento_id = %s", (documento_id,))
                cursor.executemany(
                    "INSERT INTO nia_fragmento (documento_id, titulo, contenido, embedding, nia_referencia) "
                    "VALUES (%s, %s, %s, %s, %s)",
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

    def buscar_similares(self, vector: list[float], limite: int) -> list[FragmentoRecuperado]:
        """Los `limite` fragmentos más cercanos por distancia coseno (`<=>`), que es la que indexa
        idx_nia_fragmento_embedding (HNSW, vector_cosine_ops): con otro operador la consulta no usaría el
        índice y recorrería la tabla entera."""
        with self._conectar() as conexion, conexion.cursor() as cursor:
            cursor.execute(
                "SELECT id, documento_id, titulo, contenido, nia_referencia, embedding <=> %s::vector AS d "
                "FROM nia_fragmento ORDER BY embedding <=> %s::vector LIMIT %s",
                (vector, vector, limite),
            )
            return [FragmentoRecuperado(*fila) for fila in cursor.fetchall()]

    def contar_fragmentos(self) -> int:
        with self._conectar() as conexion, conexion.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM nia_fragmento")
            return cursor.fetchone()[0]
