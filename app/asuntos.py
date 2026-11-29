"""Punto 3 del candado pedagógico: asuntos clave de la auditoría (5.1, B7c del Dr. Mendoza, 2026-10-08).

Mismo esquema que `sugerencias.py` y `procedimientos.py` —recuperar, aumentar, generar, depurar— y las
mismas defensas. Lo propio de acá:

- **Cada asunto tiene los tres campos de los docentes**: lo que hace la empresa, lo que dice la norma y lo
  que hará el auditor. Es la **planificación**: lo que hará, en futuro, nunca resultados.
- **La base trae una guía de ejemplos** (el anexo de cuestiones clave de la auditoría de España, 2018).
  Sirve de modelo de redacción, pero es de otro país: habla de «cuentas anuales», del PGC y del ICAC. El
  prompt pide los términos de Bolivia y prohíbe copiar sus hechos y sus normas locales.
- **«Lo que dice la norma» se valida sin el modelo**: si nombra una norma (NIA, NIC, NIIF, NC) que no está
  en el fragmento que cita como fuente (desde el 2026-11-29; antes bastaba con cualquier fragmento), o una
  norma solo española, el campo queda vacío y lo escribe el estudiante. Es el mismo principio que la
  fuente: no mostrar una cita que el sistema no puede respaldar.
- **Una recuperación por rondas de consultas** (`recuperar_variado`). Medido con la base de desarrollo:
  cada riesgo, buscado por su cuenta, encuentra el ejemplo de su área en la guía (contratos a largo plazo a
  0,27; impuestos diferidos a 0,26), pero en un ranking global perdía siempre contra la consulta general,
  que trae párrafos de las NIA a 0,15–0,19: los ocho fragmentos eran los mismos para cualquier proyecto.
  Acá cada consulta aporta su fragmento más cercano por ronda. Se saltan los fragmentos de un encabezado
  suelto («La respuesta del auditor»): por cortos, quedaban más cerca que cualquier ejemplo.
"""

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.embeddings import Embebedor
from app.fragmentacion import PATRON_NIA
from app.repositorio import FragmentoRecuperado, Repositorio
from app.sugerencias import (
    MAX_JUSTIFICACION,
    UMBRAL_DISTANCIA,
    _texto,
    _trozos,
    citar_fuente,
    compactar,
    fragmentos_citados,
    fragmentos_rotulados,
    parecidas,
    raices,
    referencia_de,
    sin_etiquetas,
)

# El largo de `asunto_clave.titulo` (V53).
MAX_TITULO = 200
# Los tres campos son TEXT de hasta 5000 en la base; el modelo no necesita tanto, y un campo larguísimo es
# casi siempre texto copiado de un fragmento.
MAX_CAMPO = 1500
MAX_DESCRIPCION_RIESGO = 200
MAX_RIESGOS = 6
MAX_EXISTENTES = 20
MAX_CONSULTAS = 8
# Fragmentos de una misma fuente: la guía de ejemplos tiene un caso por área, y con 2 se veían uno o dos.
POR_FUENTE = 3
# Un fragmento más corto es un encabezado suelto o un número de página: no dice nada.
MIN_CARACTERES_FRAGMENTO = 80

CONSULTA_BASE = (
    "Asuntos clave de la auditoría: las cuestiones de mayor significatividad, los riesgos significativos "
    "de incorrección material, las áreas con juicios significativos de la dirección y las estimaciones con "
    "alta incertidumbre, y cómo responde el auditor"
)

SISTEMA = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "planificar una auditoría. Sugieres asuntos clave de la auditoría: las cuestiones que, a juicio del "
    "auditor, van a pedir más atención en este encargo (riesgos significativos, cuentas materiales, "
    "estimaciones y juicios de la dirección, hechos importantes del periodo). Te basas en los datos del "
    "proyecto y en los fragmentos que se te entregan, de normas y de guías con ejemplos. Reglas: responde "
    "en español neutro y con los términos de Bolivia (estados financieros, no cuentas anuales; asuntos "
    "clave, no cuestiones clave); los ejemplos de los fragmentos son de otras entidades y de otro país: "
    "tómalos como modelo de redacción, sin copiar sus hechos, sus cifras ni sus normas locales (PGC, "
    "ICAC); como fuente escribe solo la etiqueta de un fragmento entregado (F1, F2…), y no la escribas en "
    "ningún otro campo; nombra una norma "
    "solo si aparece en los fragmentos; no repitas los asuntos ya registrados; los marcadores como "
    "ENTIDAD_01 son nombres ocultos a propósito: úsalos tal cual. El estudiante revisa tus sugerencias y "
    "decide si las acepta."
)

SISTEMA_SIN_NORMAS = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "planificar una auditoría. Sugieres asuntos clave de la auditoría: las cuestiones que, a juicio del "
    "auditor, van a pedir más atención en este encargo (riesgos significativos, cuentas materiales, "
    "estimaciones y juicios de la dirección, hechos importantes del periodo), fundamentados en los datos "
    "del proyecto que se te entregan. Esta vez no hay fragmentos normativos disponibles. Reglas: responde "
    "en español neutro y con los términos de Bolivia (estados financieros, asuntos clave); no nombres "
    "normas ni párrafos (deja fuente vacía, y en lo que dice la norma describe la exigencia en términos "
    "generales); no repitas los asuntos ya registrados; los marcadores como ENTIDAD_01 son nombres ocultos "
    "a propósito: úsalos tal cual. El estudiante revisa tus sugerencias y decide si las acepta."
)


def sistema(fragmentos: list) -> str:
    return SISTEMA if fragmentos else SISTEMA_SIN_NORMAS


ESQUEMA = {
    "type": "object",
    "properties": {
        "sugerencias": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "titulo": {"type": "string"},
                    "practica_empresa": {"type": "string"},
                    "criterio_normativo": {"type": "string"},
                    "respuesta_auditor": {"type": "string"},
                    "fuente": {"type": "string"},
                    "justificacion": {"type": "string"},
                },
                "required": [
                    "titulo",
                    "practica_empresa",
                    "criterio_normativo",
                    "respuesta_auditor",
                    "fuente",
                    "justificacion",
                ],
            },
        }
    },
    "required": ["sugerencias"],
}


def esquema(cantidad: int) -> dict[str, Any]:
    """`ESQUEMA` con la cantidad de asuntos fija. Sin ella, el modelo local devolvía uno solo en la mitad de
    las consultas (medido el 2026-10-08): con tres campos de dos o tres oraciones cada uno, cortaba antes."""
    resultado = copy.deepcopy(ESQUEMA)
    resultado["properties"]["sugerencias"] |= {"minItems": cantidad, "maxItems": cantidad}
    return resultado


@dataclass(frozen=True)
class RiesgoEntrada:
    descripcion: str
    categoria: str | None
    nivel: str | None


def consultas_de_busqueda(
    perfil: str, riesgos: list[RiesgoEntrada], adicionales: list[str] | None = None
) -> list[str]:
    """El tema, los riesgos más altos (cada uno trae el ejemplo de la guía de su área) y el contexto."""
    consultas = [CONSULTA_BASE]
    consultas.extend(
        f"Asunto clave de auditoría: {compactar(r.descripcion)[:MAX_DESCRIPCION_RIESGO]}" for r in riesgos[:4]
    )
    consultas.extend(adicionales or [])
    consultas.extend(_trozos(perfil, 400)[:2])
    return consultas[:MAX_CONSULTAS]


def recuperar_para(
    repositorio: Repositorio,
    embebedor: Embebedor,
    perfil: str,
    riesgos: list[RiesgoEntrada],
    top_k: int,
    adicionales: list[str] | None = None,
    excluir: Sequence[int] = (),
) -> list[FragmentoRecuperado]:
    return recuperar_variado(
        repositorio, embebedor, consultas_de_busqueda(perfil, riesgos, adicionales), top_k, excluir
    )


def recuperar_variado(
    repositorio: Repositorio,
    embebedor: Embebedor,
    consultas: list[str],
    top_k: int,
    excluir: Sequence[int] = (),
) -> list[FragmentoRecuperado]:
    """Los `top_k` fragmentos para el prompt, **por rondas de consultas**: en cada ronda, cada consulta (el
    tema, cada riesgo, el contexto) aporta su fragmento más cercano que todavía no esté, hasta `POR_FUENTE`
    por fuente. Sin encabezados sueltos ni los que quedan más allá de `UMBRAL_DISTANCIA`. El resultado va
    ordenado por cercanía."""
    resultados = []
    for vector in embebedor.embeber(consultas):
        resultados.append(
            [
                f
                for f in repositorio.buscar_similares(vector, top_k * 2, excluir)
                if f.distancia <= UMBRAL_DISTANCIA and len(compactar(f.contenido)) >= MIN_CARACTERES_FRAGMENTO
            ]
        )
    elegidos: dict[int, FragmentoRecuperado] = {}
    por_fuente: dict[str, int] = {}
    hubo_nuevos = True
    while hubo_nuevos and len(elegidos) < top_k:
        hubo_nuevos = False
        for candidatos in resultados:
            f = next(
                (
                    f
                    for f in candidatos
                    if f.id not in elegidos and por_fuente.get(referencia_de(f), 0) < POR_FUENTE
                ),
                None,
            )
            if f is None:
                continue
            elegidos[f.id] = f
            por_fuente[referencia_de(f)] = por_fuente.get(referencia_de(f), 0) + 1
            hubo_nuevos = True
            if len(elegidos) == top_k:
                break
    return sorted(elegidos.values(), key=lambda f: f.distancia)


def armar_prompt(
    perfil: str,
    riesgos: list[RiesgoEntrada],
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    secciones: list[str] | None = None,
) -> str:
    partes = ["PERFIL DE LA ENTIDAD:", perfil or "(sin datos)"]
    partes.append("\nRIESGOS DE LA MATRIZ (4.3), de mayor a menor nivel:")
    if riesgos:
        for r in riesgos[:MAX_RIESGOS]:
            detalles = ", ".join(
                x for x in (r.categoria, f"nivel {r.nivel.lower()}" if r.nivel else None) if x
            )
            descripcion = compactar(r.descripcion)[:MAX_DESCRIPCION_RIESGO]
            partes.append(f"- {descripcion}" + (f" ({detalles})" if detalles else ""))
    else:
        partes.append("(todavía no hay riesgos registrados)")
    partes.extend(f"\n{s}" for s in secciones or [])
    partes.append("\nFRAGMENTOS DE LA BASE DE CONOCIMIENTOS:")
    if fragmentos:
        partes.extend(fragmentos_rotulados(fragmentos))
    else:
        partes.append("(no hay: fundamenta cada asunto en los datos del proyecto)")
    if existentes:
        partes.append("\nASUNTOS CLAVE YA REGISTRADOS (no los repitas):")
        partes.extend(f"- {compactar(t)[:MAX_DESCRIPCION_RIESGO]}" for t in existentes[:MAX_EXISTENTES])
    partes.append(
        f"\nSugiere {maximo} asuntos clave distintos de esta auditoría, los de mayor significatividad. "
        "Para cada uno: titulo (pocas palabras: el área o el asunto); practica_empresa (dos o tres "
        "oraciones: qué hace la entidad con este asunto y por qué pide atención, con datos del proyecto); "
        "respuesta_auditor (dos o tres oraciones, en futuro: qué procedimientos aplicará el auditor; es la "
        "planificación y todavía no hay resultados, y el auditor no corrige los registros de la entidad); "
        # 2026-11-25: el criterio va atado a su fuente. Antes la fuente era «el fragmento que más se relaciona
        # con el asunto», y un criterio contable (ingresos por grado de avance) salía citando la NIA 701, que
        # trata de cómo comunicar los asuntos clave y no dice nada de eso.
        + (
            "criterio_normativo (una o dos oraciones: qué exige el marco contable o de auditoría sobre este "
            "asunto en particular, no qué es un asunto clave ni cómo se comunica); fuente (la etiqueta del "
            "fragmento que dice lo que escribiste en criterio_normativo, como F1: solo la etiqueta, nunca el "
            "nombre de una sección de arriba; vacía si ningún fragmento lo dice, y entonces no nombres "
            "normas en criterio_normativo); "
            if fragmentos
            else "criterio_normativo (una o dos oraciones: qué exige el marco normativo sobre este asunto); "
            "fuente (déjala vacía: no hay fragmentos); "
        )
        + "y justificacion (una oración con tus palabras: por qué es un asunto clave de esta entidad, y "
        "entre paréntesis de dónde sale: perfil, riesgo, materialidad, hallazgo u observación del "
        "revisor). Da prioridad a los riesgos de nivel alto y a las cuentas materiales. Si el contexto no "
        "alcanza para fundamentar alguno, dilo en su justificación en vez de inventar datos de la entidad."
    )
    return "\n".join(partes)


def depurar(
    respuesta: dict[str, Any],
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
) -> list[dict[str, Any]]:
    crudas = respuesta.get("sugerencias")
    if not isinstance(crudas, list):
        return []
    vistas = [raices(t) for t in existentes]
    resultado: list[dict[str, Any]] = []
    for s in crudas:
        if not isinstance(s, dict):
            continue
        titulo = sin_etiquetas(_texto(s.get("titulo")))[:MAX_TITULO].strip()
        if not titulo:
            continue
        propias = raices(titulo)
        if any(parecidas(propias, otra) for otra in vistas):
            continue
        vistas.append(propias)
        citados = fragmentos_citados(_texto(s.get("fuente")), fragmentos)
        criterio = criterio_respaldado(_campo(s.get("criterio_normativo")), citados)
        resultado.append(
            {
                "titulo": titulo,
                "practica_empresa": _campo(s.get("practica_empresa")),
                "criterio_normativo": criterio,
                "respuesta_auditor": _campo(s.get("respuesta_auditor")),
                "fuente": citar_fuente(_texto(s.get("fuente")), fragmentos),
                "justificacion": sin_etiquetas(_texto(s.get("justificacion")))[:MAX_JUSTIFICACION] or None,
            }
        )
        if len(resultado) == maximo:
            break
    return resultado


# Normas que se pueden comprobar contra los fragmentos: NIA 315, NIC 36, NIIF 15, NC 3 (las Normas de
# Contabilidad de Bolivia). El número es lo que se compara.
_NORMAS = [
    ("NIA", PATRON_NIA),
    ("NIC", re.compile(r"(?<![A-Za-z])NIC[\s_-]*(\d{1,2})(?!\d)", re.IGNORECASE)),
    ("NIIF", re.compile(r"(?<![A-Za-z])NIIF[\s_-]*(\d{1,2})(?!\d)", re.IGNORECASE)),
    ("NC", re.compile(r"(?<![A-Za-z])NC[\s_-]*(?:N[°º.]?\s*)?(\d{1,2})(?!\d)")),
]
# Normas y organismos solo de España, que trae la guía de ejemplos: en Bolivia no rigen, y citarlos engaña.
_SOLO_ESPANA = re.compile(
    r"\bPGC\b|plan general de contabilidad|\bICAC\b|NIIF[\s-]*UE|uni[oó]n europea|real decreto|"
    r"ley de auditor[ií]a de cuentas|\bNRV\b|norma de registro y valoraci[oó]n",
    re.IGNORECASE,
)


def normas_en(texto: str) -> set[str]:
    return {f"{tipo} {int(n)}" for tipo, patron in _NORMAS for n in patron.findall(texto or "")}


def criterio_respaldado(texto: str | None, citados: list[FragmentoRecuperado]) -> str | None:
    """«Lo que dice la norma», solo si las normas que nombra están en el fragmento que la sugerencia cita como
    fuente (`citados`, ver `fragmentos_citados`) y ninguna es de España. Si no, vacío: el estudiante lo
    escribe. No se corrige a medias: una oración sin su norma cambia de sentido.

    Hasta el 2026-11-29 se comparaba con **todos** los fragmentos entregados, y un criterio de la NIC 36 podía
    salir citado con la NIA 701 porque la NIC 36 aparecía en otro fragmento. Sin fuente, un criterio que
    nombra normas queda vacío (la regla del prompt, «fuente vacía, entonces no nombres normas», hecha
    cumplir); uno que no nombra ninguna se conserva."""
    if not texto:
        return None
    if _SOLO_ESPANA.search(texto):
        return None
    disponibles: set[str] = set()
    for f in citados:
        for fuente in (f.contenido, f.nia_referencia, f.titulo):
            disponibles |= normas_en(fuente or "")
    return texto if normas_en(texto) <= disponibles else None


def _campo(valor: Any) -> str | None:
    return sin_etiquetas(_texto(valor))[:MAX_CAMPO] or None
