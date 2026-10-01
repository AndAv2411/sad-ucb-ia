"""Servicio de IA del SAD-UCB.

Solo el backend lo invoca (en producción, Cloud Run con ingreso interno). Contrato: HANDOFF.md §7 del
backend, y el cliente que lo consume es `shared/ia/HttpIaClient` allí.
"""

import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app import contexto as contexto_proyecto
from app import procedimientos
from app.config import Configuracion
from app.embeddings import Embebedor, EmbebedorFastembed
from app.errores import DocumentoInexistente, DocumentoNoProcesable
from app.extraccion import extraer_texto
from app.fragmentacion import fragmentar, titulo_de
from app.llm import ProveedorLlm, ProveedorNoDisponible, crear_proveedor
from app.repositorio import Repositorio, RepositorioPostgres
from app.sugerencias import (
    ESQUEMA,
    SISTEMA,
    Cuestionario,
    armar_prompt,
    consultas_de_busqueda,
    depurar,
    recortar,
    recuperar,
    referencia_de,
    texto_del_perfil,
)

log = logging.getLogger("sad_ucb_ia")
# uvicorn configura solo sus propios loggers: sin esto, los INFO del servicio (cuántos fragmentos se
# indexaron, cuántos tokens ocupó cada consulta) no aparecían en ninguna parte; solo se veían los WARNING.
if not log.handlers:
    _salida = logging.StreamHandler()
    _salida.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    log.addHandler(_salida)
    log.setLevel(logging.INFO)
    log.propagate = False


class PerfilEntidad(BaseModel):
    """Sub-fases 1.1 y 1.2, ya enmascaradas por el backend. Todo opcional: se sugiere con lo que haya."""

    sector_economico: str | None = None
    actividad_principal: str | None = None
    estructura_propiedad: str | None = None
    principales_clientes: str | None = None
    marco_regulatorio: str | None = None
    marco_normativo: str | None = None
    factores_economicos: str | None = None
    objetivos_estrategias: str | None = None


class CuestionarioEntrada(BaseModel):
    nombre: str = Field(max_length=300)
    texto: str = Field(max_length=500_000)


class SolicitudSugerirRiesgos(BaseModel):
    proyecto_id: int
    perfil_entidad: PerfilEntidad = PerfilEntidad()
    cuestionarios: list[CuestionarioEntrada] = Field(default_factory=list, max_length=50)
    riesgos_existentes: list[str] = Field(default_factory=list, max_length=500)
    maximo: int = Field(default=5, ge=1, le=10)
    top_k: int = Field(default=5, ge=1, le=10)
    contexto: contexto_proyecto.ContextoProyecto | None = None
    # Los ciclos de auditoría del proyecto: si hay, cada sugerencia se cuelga de uno (2026-09-30).
    ciclos: list[str] = Field(default_factory=list, max_length=100)


class RiesgoParaProcedimientos(BaseModel):
    id: int
    descripcion: str = Field(min_length=1, max_length=5000)
    categoria: str | None = Field(default=None, max_length=60)
    nivel: str | None = Field(default=None, max_length=20)
    deteccion: str | None = Field(default=None, max_length=20)
    estrategia: str | None = Field(default=None, max_length=5000)
    comentarios: str | None = Field(default=None, max_length=5000)


class SolicitudSugerirProcedimientos(BaseModel):
    proyecto_id: int
    riesgos: list[RiesgoParaProcedimientos] = Field(min_length=1, max_length=10)
    procedimientos_existentes: list[str] = Field(default_factory=list, max_length=500)
    maximo: int = Field(default=6, ge=1, le=12)
    por_riesgo: int = Field(default=2, ge=1, le=4)
    top_k: int = Field(default=6, ge=1, le=10)
    contexto: contexto_proyecto.ContextoProyecto | None = None


def crear_app(
    config: Configuracion | None = None,
    *,
    embebedor: Embebedor | None = None,
    repositorio: Repositorio | None = None,
    proveedor_llm: ProveedorLlm | None = None,
    usar_llm: bool = True,
) -> FastAPI:
    """Las dependencias se pueden inyectar: los tests pasan dobles y no necesitan base ni modelos."""
    config = config or Configuracion()

    @asynccontextmanager
    async def ciclo_de_vida(app: FastAPI):
        app.state.config = config
        app.state.repositorio = repositorio or RepositorioPostgres(config.database_url)
        # El modelo de embeddings se carga al arrancar: tarda unos segundos (y la primera vez se descarga),
        # y es mejor pagarlo acá que en la primera petición de indexación.
        app.state.embebedor = embebedor or EmbebedorFastembed(
            config.modelo_embeddings, config.dimension_embeddings
        )
        app.state.llm = proveedor_llm if proveedor_llm is not None else _proveedor_o_nada(config, usar_llm)
        if app.state.llm is not None and config.llm_precargar and proveedor_llm is None:
            # En segundo plano: el servicio arranca y ya indexa mientras el modelo sube a la GPU. Si la
            # precarga falla, la indexación no se entera: no usa el modelo de lenguaje.
            threading.Thread(target=_precargar, args=(app.state.llm,), daemon=True).start()
        yield

    app = FastAPI(title="SAD-UCB · servicio de IA", lifespan=ciclo_de_vida)

    @app.post("/ia/documentos/{documento_id}")
    def indexar_documento(
        documento_id: int, request: Request, archivo: Annotated[UploadFile, File()]
    ) -> dict:
        """Incorpora un documento del diccionario a la base de conocimientos, o lo reindexa. Reemplaza de
        forma atómica sus fragmentos anteriores."""
        cfg: Configuracion = request.app.state.config
        contenido = archivo.file.read(cfg.max_tamano_bytes + 1)
        try:
            if len(contenido) > cfg.max_tamano_bytes:
                raise DocumentoNoProcesable(
                    413, f"El documento supera el tamaño máximo ({cfg.max_tamano_bytes // (1024 * 1024)} MB)."
                )
            nombre = archivo.filename or "documento"
            texto = extraer_texto(nombre, contenido)
            fragmentos = fragmentar(texto, nombre, cfg.fragmento_max_caracteres, cfg.fragmento_solapamiento)
            vectores = request.app.state.embebedor.embeber([f.contenido for f in fragmentos])
            total = request.app.state.repositorio.reemplazar_fragmentos(
                documento_id, titulo_de(nombre), fragmentos, vectores
            )
        except DocumentoNoProcesable as ex:
            raise HTTPException(status_code=ex.estado, detail=ex.detalle) from ex
        except DocumentoInexistente as ex:
            # 404 y no 4xx del documento: es un error del backend, no algo que el usuario pueda corregir.
            # Spring lo trata como "IA no disponible" y lo deja en su log.
            raise HTTPException(status_code=404, detail=f"No existe el documento {documento_id}") from ex
        log.info("Documento %s indexado: %s fragmentos", documento_id, total)
        return {"fragmentos": total}

    @app.delete("/ia/documentos/{documento_id}")
    def retirar_documento(documento_id: int, request: Request) -> dict:
        eliminados = request.app.state.repositorio.eliminar_fragmentos(documento_id)
        log.info("Documento %s retirado: %s fragmentos eliminados", documento_id, eliminados)
        return {"eliminados": eliminados}

    @app.post("/ia/extraer-texto")
    def extraer(request: Request, archivo: Annotated[UploadFile, File()]) -> dict:
        """El texto de un cuestionario de control interno (3.1), para que el backend lo enmascare antes de
        mandarlo en /ia/sugerir-riesgos. No guarda nada: es la misma extracción que la de la base de
        conocimientos, expuesta para que el backend no necesite su propio lector de PDF."""
        cfg: Configuracion = request.app.state.config
        contenido = archivo.file.read(cfg.max_tamano_bytes + 1)
        try:
            if len(contenido) > cfg.max_tamano_bytes:
                raise DocumentoNoProcesable(413, "El documento supera el tamaño máximo.")
            texto = extraer_texto(archivo.filename or "documento", contenido, admite_excel=True)
        except DocumentoNoProcesable as ex:
            raise HTTPException(status_code=ex.estado, detail=ex.detalle) from ex
        return {"texto": texto}

    @app.post("/ia/sugerir-riesgos")
    def sugerir_riesgos(solicitud: SolicitudSugerirRiesgos, request: Request) -> dict[str, Any]:
        """Punto 1 del candado pedagógico. Devuelve sugerencias; **no guarda nada**: qué entra a la matriz lo
        decide el estudiante, y lo guarda el backend. Detalle del flujo en app/sugerencias.py.

        409: la base de conocimientos está vacía (sin normas no hay a qué anclar las sugerencias).
        503: el modelo de lenguaje no está disponible."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio

        contexto = recortar(
            texto_del_perfil(solicitud.perfil_entidad.model_dump()),
            [Cuestionario(c.nombre, c.texto) for c in solicitud.cuestionarios],
        )
        fragmentos = recuperar(
            repositorio,
            request.app.state.embebedor,
            consultas_de_busqueda(contexto, contexto_proyecto.consultas(solicitud.contexto)),
            solicitud.top_k,
        )
        secciones, secciones_recortadas = contexto_proyecto.secciones(solicitud.contexto)
        usuario = armar_prompt(
            contexto, fragmentos, solicitud.riesgos_existentes, solicitud.maximo, secciones, solicitud.ciclos
        )
        try:
            respuesta = llm.generar_json(SISTEMA, usuario, ESQUEMA)
        except ProveedorNoDisponible as ex:
            log.warning("Sugerencia de riesgos del proyecto %s: %s", solicitud.proyecto_id, ex)
            raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió.") from ex
        sugerencias = depurar(
            respuesta, fragmentos, solicitud.riesgos_existentes, solicitud.maximo, solicitud.ciclos
        )
        log.info(
            "Proyecto %s: %s sugerencias de riesgo (%s fragmentos)",
            solicitud.proyecto_id,
            len(sugerencias),
            len(fragmentos),
        )
        return {
            "sugerencias": sugerencias,
            "fragmentos": [
                {
                    "documento_id": f.documento_id,
                    "referencia": referencia_de(f),
                    "distancia": round(f.distancia, 4),
                }
                for f in fragmentos
            ],
            "contexto_recortado": contexto.recortado or secciones_recortadas,
            "modelo": f"{llm.nombre}/{llm.modelo}",
            # Lo que se le mandó al modelo, tal cual y enmascarado: el backend lo guarda en rag_consulta_log.
            "prompt_usado": f"{SISTEMA}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.post("/ia/sugerir-procedimientos")
    def sugerir_procedimientos(solicitud: SolicitudSugerirProcedimientos, request: Request) -> dict[str, Any]:
        """Punto 2 del candado pedagógico: procedimientos del programa (5.3) para los riesgos de 4.3. Como
        /ia/sugerir-riesgos, **no guarda nada**, y con los mismos errores: 409 sin normas, 503 sin modelo."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio
        riesgos = [
            procedimientos.RiesgoEntrada(
                r.id, r.descripcion, r.categoria, r.nivel, r.deteccion, r.estrategia, r.comentarios
            )
            for r in solicitud.riesgos
        ]
        fragmentos = procedimientos.recuperar_para(
            repositorio,
            request.app.state.embebedor,
            riesgos,
            solicitud.top_k,
            contexto_proyecto.consultas(solicitud.contexto),
        )
        secciones, secciones_recortadas = contexto_proyecto.secciones(solicitud.contexto)
        usuario = procedimientos.armar_prompt(
            riesgos,
            fragmentos,
            solicitud.procedimientos_existentes,
            solicitud.maximo,
            solicitud.por_riesgo,
            secciones,
        )
        try:
            respuesta = llm.generar_json(procedimientos.SISTEMA, usuario, procedimientos.ESQUEMA)
        except ProveedorNoDisponible as ex:
            log.warning("Procedimientos del proyecto %s: %s", solicitud.proyecto_id, ex)
            raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió.") from ex
        sugerencias = procedimientos.depurar(
            respuesta,
            riesgos,
            fragmentos,
            solicitud.procedimientos_existentes,
            solicitud.maximo,
            solicitud.por_riesgo,
        )
        log.info("Proyecto %s: %s procedimientos sugeridos", solicitud.proyecto_id, len(sugerencias))
        return {
            "sugerencias": sugerencias,
            "fragmentos": [
                {
                    "documento_id": f.documento_id,
                    "referencia": referencia_de(f),
                    "distancia": round(f.distancia, 4),
                }
                for f in fragmentos
            ],
            "modelo": f"{llm.nombre}/{llm.modelo}",
            "prompt_usado": f"{procedimientos.SISTEMA}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.get("/health")
    def salud(request: Request) -> dict[str, Any]:
        """200 mientras el servicio pueda indexar. El modelo de lenguaje se informa aparte: si Ollama está
        caído, el servicio sigue sirviendo para la base de conocimientos."""
        llm: ProveedorLlm | None = request.app.state.llm
        return {
            "estado": "ok",
            "embeddings": {
                "modelo": request.app.state.config.modelo_embeddings,
                "dimension": request.app.state.embebedor.dimension,
            },
            "llm": llm.estado() if llm is not None else {"disponible": False, "motivo": "deshabilitado"},
        }

    return app


def _llm_o_503(request: Request) -> ProveedorLlm:
    """Lo que necesitan los dos puntos del candado antes de hacer nada: normas indexadas (409 si no, que es un
    estado que el administrador corrige desde el diccionario) y un modelo de lenguaje (503 si no)."""
    if request.app.state.repositorio.contar_fragmentos() == 0:
        raise HTTPException(
            status_code=409,
            detail="La base de conocimientos de la IA está vacía: incorpora al menos una NIA desde el "
            "diccionario.",
        )
    llm: ProveedorLlm | None = request.app.state.llm
    if llm is None:
        raise HTTPException(status_code=503, detail="El modelo de lenguaje no está disponible.")
    return llm


def _proveedor_o_nada(config: Configuracion, usar_llm: bool) -> ProveedorLlm | None:
    if not usar_llm:
        return None
    try:
        return crear_proveedor(config)
    except ValueError as ex:
        # Un proveedor mal configurado no tumba el servicio: la base de conocimientos no lo necesita.
        log.error("%s El servicio sigue, sin modelo de lenguaje.", ex)
        return None


def _precargar(llm: ProveedorLlm) -> None:
    try:
        llm.precargar()
        log.info("Modelo %s precargado en %s", llm.modelo, llm.nombre)
    except ProveedorNoDisponible as ex:
        log.warning("%s. La primera consulta pagará la carga del modelo.", ex)


app = crear_app()
