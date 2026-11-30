"""Servicio de IA del SAD-UCB.

Solo el backend lo invoca (en producción, Cloud Run con ingreso interno). Contrato: HANDOFF.md §7 del
backend, y el cliente que lo consume es `shared/ia/HttpIaClient` allí.
"""

import logging
import threading
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app import asuntos, preguntas, procedimientos
from app import contexto as contexto_proyecto
from app.config import Configuracion
from app.embeddings import Embebedor, EmbebedorFastembed
from app.errores import DocumentoInexistente, DocumentoNoProcesable
from app.extraccion import extraer_texto
from app.fragmentacion import fragmentar, titulo_de
from app.guardia import Guardia
from app.llm import ProveedorLlm, ProveedorNoDisponible, crear_proveedor
from app.repositorio import Repositorio, RepositorioPostgres
from app.sugerencias import (
    ESQUEMA,
    MAX_CARACTERES_PERFIL,
    RESPALDO_BASE_VACIA,
    RESPALDO_NORMATIVO,
    RESPALDO_SIN_RELEVANTES,
    Cuestionario,
    armar_prompt,
    consultas_de_busqueda,
    depurar,
    recortar,
    recuperar,
    referencia_de,
    sistema,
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
    # Desde el 2026-11-11 (V69 del backend): NIA 250 en la 1.1; entorno de TI y partes relacionadas en la 1.2.
    cumplimiento_leyes: str | None = None
    entorno_ti: str | None = None
    partes_relacionadas: str | None = None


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
    # Documentos de la base que esta sugerencia no consulta (2026-10-09): los que el administrador limitó a
    # otros usos.
    excluir_documentos: list[int] = Field(default_factory=list, max_length=1000)


class RiesgoParaProcedimientos(BaseModel):
    id: int
    descripcion: str = Field(min_length=1, max_length=5000)
    categoria: str | None = Field(default=None, max_length=60)
    nivel: str | None = Field(default=None, max_length=20)
    deteccion: str | None = Field(default=None, max_length=20)
    estrategia: str | None = Field(default=None, max_length=5000)
    comentarios: str | None = Field(default=None, max_length=5000)


class RiesgoParaAsuntos(BaseModel):
    descripcion: str = Field(min_length=1, max_length=5000)
    categoria: str | None = Field(default=None, max_length=60)
    nivel: str | None = Field(default=None, max_length=20)


class SolicitudSugerirAsuntosClave(BaseModel):
    """Asuntos clave de la 5.1 (B7c, 2026-10-08). Los riesgos de 4.3 llegan de mayor a menor nivel."""

    proyecto_id: int
    perfil_entidad: PerfilEntidad = PerfilEntidad()
    riesgos: list[RiesgoParaAsuntos] = Field(default_factory=list, max_length=30)
    asuntos_existentes: list[str] = Field(default_factory=list, max_length=100)
    maximo: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=6, ge=1, le=10)
    contexto: contexto_proyecto.ContextoProyecto | None = None
    # Documentos de la base que esta sugerencia no consulta (2026-10-09): los que el administrador limitó a
    # otros usos.
    excluir_documentos: list[int] = Field(default_factory=list, max_length=1000)


class SolicitudSugerirPreguntasControl(BaseModel):
    """Preguntas del cuestionario de control interno de la 3.1 (2026-11-30). Sin ciclo, son de la entidad en
    su conjunto. Todo llega enmascarado desde el backend."""

    proyecto_id: int
    perfil_entidad: PerfilEntidad = PerfilEntidad()
    ciclo: str | None = Field(default=None, max_length=200)
    # Narrativa del proceso y prueba de recorrido del ciclo (3.2, V70 del backend), si ya están.
    entendimiento: str | None = Field(default=None, max_length=20_000)
    preguntas_existentes: list[str] = Field(default_factory=list, max_length=500)
    maximo: int = Field(default=5, ge=1, le=8)
    top_k: int = Field(default=6, ge=1, le=10)
    contexto: contexto_proyecto.ContextoProyecto | None = None
    excluir_documentos: list[int] = Field(default_factory=list, max_length=1000)


class SolicitudSugerirProcedimientos(BaseModel):
    proyecto_id: int
    riesgos: list[RiesgoParaProcedimientos] = Field(min_length=1, max_length=10)
    procedimientos_existentes: list[str] = Field(default_factory=list, max_length=500)
    maximo: int = Field(default=6, ge=1, le=12)
    por_riesgo: int = Field(default=2, ge=1, le=4)
    top_k: int = Field(default=6, ge=1, le=10)
    contexto: contexto_proyecto.ContextoProyecto | None = None
    # Documentos de la base que esta sugerencia no consulta (2026-10-09): los que el administrador limitó a
    # otros usos.
    excluir_documentos: list[int] = Field(default_factory=list, max_length=1000)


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
        app.state.repositorio = repositorio or RepositorioPostgres(
            config.database_url, config.modelo_embeddings
        )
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

    documentacion = config.documentacion
    app = FastAPI(
        title="SAD-UCB · servicio de IA",
        lifespan=ciclo_de_vida,
        docs_url="/docs" if documentacion else None,
        redoc_url="/redoc" if documentacion else None,
        openapi_url="/openapi.json" if documentacion else None,
    )
    token = config.token.get_secret_value().strip()
    if not token:
        log.warning(
            "Sin SAD_UCB_IA_TOKEN: el servicio atiende a cualquiera que lo alcance. Solo para desarrollo "
            "local, escuchando en 127.0.0.1; en Cloud Run el token es obligatorio."
        )
    app.add_middleware(Guardia, token=token, max_cuerpo_bytes=config.max_cuerpo_bytes)

    @app.post("/ia/documentos/{documento_id}")
    def indexar_documento(
        documento_id: int,
        request: Request,
        archivo: Annotated[UploadFile, File()],
        titulo: Annotated[str | None, Form()] = None,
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
            # El nombre que el documento tiene en el diccionario (2026-10-08): es el que el estudiante ve y
            # puede abrir, y es la cita cuando el documento no es una norma. Sin él, el nombre del archivo.
            titulo_documento = (titulo or "").strip()[:200] or titulo_de(nombre)
            texto = extraer_texto(nombre, contenido)
            fragmentos = fragmentar(
                texto, nombre, cfg.fragmento_max_caracteres, cfg.fragmento_solapamiento, titulo_documento
            )
            vectores = request.app.state.embebedor.embeber([f.contenido for f in fragmentos])
            total = request.app.state.repositorio.reemplazar_fragmentos(
                documento_id, titulo_documento, fragmentos, vectores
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

        Sin base de conocimientos (o sin fragmentos que tengan que ver) **responde igual**, con lo del
        proyecto y sin citas, y lo dice en `respaldo` (2026-10-08; antes era un 409 y la IA quedaba
        inutilizable).
        503: el modelo de lenguaje no está disponible."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio

        contexto = recortar(
            texto_del_perfil(solicitud.perfil_entidad.model_dump()),
            [Cuestionario(c.nombre, c.texto) for c in solicitud.cuestionarios],
        )
        fragmentos, respaldo = _recuperar_con_respaldo(
            request,
            lambda: recuperar(
                repositorio,
                request.app.state.embebedor,
                consultas_de_busqueda(contexto, contexto_proyecto.consultas(solicitud.contexto)),
                solicitud.top_k,
                solicitud.excluir_documentos,
            ),
            solicitud.excluir_documentos,
        )
        secciones, secciones_recortadas = contexto_proyecto.secciones(solicitud.contexto)
        usuario = armar_prompt(
            contexto, fragmentos, solicitud.riesgos_existentes, solicitud.maximo, secciones, solicitud.ciclos
        )
        instrucciones = sistema(fragmentos)
        try:
            respuesta = llm.generar_json(instrucciones, usuario, ESQUEMA)
        except ProveedorNoDisponible as ex:
            log.warning("Sugerencia de riesgos del proyecto %s: %s", solicitud.proyecto_id, ex)
            raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió.") from ex
        sugerencias = depurar(
            respuesta, fragmentos, solicitud.riesgos_existentes, solicitud.maximo, solicitud.ciclos
        )
        log.info(
            "Proyecto %s: %s sugerencias de riesgo (%s fragmentos, %s)",
            solicitud.proyecto_id,
            len(sugerencias),
            len(fragmentos),
            respaldo,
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
            "respaldo": respaldo,
            "modelo": f"{llm.nombre}/{llm.modelo}",
            # Lo que se le mandó al modelo, tal cual y enmascarado: el backend lo guarda en rag_consulta_log.
            "prompt_usado": f"{instrucciones}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.post("/ia/sugerir-procedimientos")
    def sugerir_procedimientos(solicitud: SolicitudSugerirProcedimientos, request: Request) -> dict[str, Any]:
        """Punto 2 del candado pedagógico: procedimientos del programa (5.3) para los riesgos de 4.3. Como
        /ia/sugerir-riesgos, **no guarda nada**, responde también sin base (`respaldo`) y da 503 sin
        modelo."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio
        riesgos = [
            procedimientos.RiesgoEntrada(
                r.id, r.descripcion, r.categoria, r.nivel, r.deteccion, r.estrategia, r.comentarios
            )
            for r in solicitud.riesgos
        ]
        fragmentos, respaldo = _recuperar_con_respaldo(
            request,
            lambda: procedimientos.recuperar_para(
                repositorio,
                request.app.state.embebedor,
                riesgos,
                solicitud.top_k,
                contexto_proyecto.consultas(solicitud.contexto),
                solicitud.excluir_documentos,
            ),
            solicitud.excluir_documentos,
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
        instrucciones = procedimientos.sistema(fragmentos)
        try:
            respuesta = llm.generar_json(instrucciones, usuario, procedimientos.ESQUEMA)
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
        log.info(
            "Proyecto %s: %s procedimientos sugeridos (%s fragmentos, %s)",
            solicitud.proyecto_id,
            len(sugerencias),
            len(fragmentos),
            respaldo,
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
            "respaldo": respaldo,
            "modelo": f"{llm.nombre}/{llm.modelo}",
            "prompt_usado": f"{instrucciones}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.post("/ia/sugerir-asuntos-clave")
    def sugerir_asuntos_clave(solicitud: SolicitudSugerirAsuntosClave, request: Request) -> dict[str, Any]:
        """Punto 3 del candado pedagógico: asuntos clave de la 5.1 (B7c, 2026-10-08). Como las otras dos,
        **no guarda nada**, responde también sin base (`respaldo`) y da 503 sin modelo. Detalle en
        app/asuntos.py."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio
        perfil = texto_del_perfil(solicitud.perfil_entidad.model_dump())[:MAX_CARACTERES_PERFIL]
        riesgos = [asuntos.RiesgoEntrada(r.descripcion, r.categoria, r.nivel) for r in solicitud.riesgos]
        fragmentos, respaldo = _recuperar_con_respaldo(
            request,
            lambda: asuntos.recuperar_para(
                repositorio,
                request.app.state.embebedor,
                perfil,
                riesgos,
                solicitud.top_k,
                contexto_proyecto.consultas(solicitud.contexto),
                solicitud.excluir_documentos,
            ),
            solicitud.excluir_documentos,
        )
        secciones, secciones_recortadas = contexto_proyecto.secciones(solicitud.contexto)
        usuario = asuntos.armar_prompt(
            perfil, riesgos, fragmentos, solicitud.asuntos_existentes, solicitud.maximo, secciones
        )
        instrucciones = asuntos.sistema(fragmentos)
        try:
            respuesta = llm.generar_json(instrucciones, usuario, asuntos.esquema(solicitud.maximo))
        except ProveedorNoDisponible as ex:
            log.warning("Asuntos clave del proyecto %s: %s", solicitud.proyecto_id, ex)
            raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió.") from ex
        sugerencias = asuntos.depurar(respuesta, fragmentos, solicitud.asuntos_existentes, solicitud.maximo)
        log.info(
            "Proyecto %s: %s asuntos clave sugeridos (%s fragmentos, %s)",
            solicitud.proyecto_id,
            len(sugerencias),
            len(fragmentos),
            respaldo,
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
            "contexto_recortado": secciones_recortadas,
            "respaldo": respaldo,
            "modelo": f"{llm.nombre}/{llm.modelo}",
            "prompt_usado": f"{instrucciones}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.post("/ia/sugerir-preguntas-control")
    def sugerir_preguntas_control(
        solicitud: SolicitudSugerirPreguntasControl, request: Request
    ) -> dict[str, Any]:
        """Preguntas para el cuestionario de control interno de la 3.1 (2026-11-30). Como los puntos del
        candado, **no guarda nada**, responde también sin base (`respaldo`) y da 503 sin modelo. Detalle en
        app/preguntas.py."""
        llm = _llm_o_503(request)
        repositorio: Repositorio = request.app.state.repositorio
        perfil = texto_del_perfil(solicitud.perfil_entidad.model_dump())[:MAX_CARACTERES_PERFIL]
        entendimiento = solicitud.entendimiento or ""
        fragmentos, respaldo = _recuperar_con_respaldo(
            request,
            lambda: preguntas.recuperar_para(
                repositorio,
                request.app.state.embebedor,
                solicitud.ciclo,
                perfil,
                entendimiento,
                solicitud.top_k,
                contexto_proyecto.consultas(solicitud.contexto),
                solicitud.excluir_documentos,
            ),
            solicitud.excluir_documentos,
        )
        secciones, secciones_recortadas = contexto_proyecto.secciones(solicitud.contexto)
        usuario = preguntas.armar_prompt(
            solicitud.ciclo,
            perfil,
            entendimiento,
            fragmentos,
            solicitud.preguntas_existentes,
            solicitud.maximo,
            secciones,
        )
        instrucciones = preguntas.sistema(fragmentos)
        try:
            respuesta = llm.generar_json(instrucciones, usuario, preguntas.esquema(solicitud.maximo))
        except ProveedorNoDisponible as ex:
            log.warning("Preguntas de control del proyecto %s: %s", solicitud.proyecto_id, ex)
            raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió.") from ex
        sugerencias = preguntas.depurar(
            respuesta, fragmentos, solicitud.preguntas_existentes, solicitud.maximo
        )
        log.info(
            "Proyecto %s: %s preguntas de control sugeridas (%s fragmentos, %s)",
            solicitud.proyecto_id,
            len(sugerencias),
            len(fragmentos),
            respaldo,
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
            "contexto_recortado": secciones_recortadas,
            "respaldo": respaldo,
            "modelo": f"{llm.nombre}/{llm.modelo}",
            "prompt_usado": f"{instrucciones}\n\n{usuario}",
            "respuesta_modelo": respuesta,
        }

    @app.get("/ia/base")
    def base(request: Request) -> dict[str, Any]:
        """Qué hay en la base de conocimientos, para el administrador del diccionario (2026-10-08). Los
        fragmentos de otro modelo de embeddings cuentan aparte: la búsqueda no los usa hasta que se
        reindexen."""
        estado = request.app.state.repositorio.estado_base()
        return {
            "documentos": estado.documentos,
            "fragmentos": estado.fragmentos,
            "desactualizados": estado.desactualizados,
            "modelo_embeddings": request.app.state.config.modelo_embeddings,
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
    """Lo único que los dos puntos del candado necesitan antes de hacer nada: un modelo de lenguaje (503 si
    no). Hasta el 2026-10-08 también exigían normas indexadas (409); ahora sin normas se responde igual, sin
    citas."""
    llm: ProveedorLlm | None = request.app.state.llm
    if llm is None:
        raise HTTPException(status_code=503, detail="El modelo de lenguaje no está disponible.")
    return llm


def _recuperar_con_respaldo(request: Request, buscar, excluir: Sequence[int] = ()) -> tuple[list, str]:
    """Los fragmentos para el prompt y cuánto respaldo normativo tuvo la consulta. Con la base vacía ni se
    busca: no hay contra qué, y embeber las consultas cuesta tiempo. «Vacía» es para esta sugerencia: sin los
    documentos que el administrador limitó a otros usos."""
    if request.app.state.repositorio.contar_fragmentos(excluir) == 0:
        return [], RESPALDO_BASE_VACIA
    fragmentos = buscar()
    return fragmentos, RESPALDO_NORMATIVO if fragmentos else RESPALDO_SIN_RELEVANTES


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
