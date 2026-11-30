"""Preguntas para el cuestionario de control interno de la 3.1 (pedido del Dr. Mendoza, 2026-11-29).

Mismo esquema que `asuntos.py` —recuperar, aumentar, generar, depurar— y las mismas defensas: no guarda
nada, solo cita fragmentos entregados y el backend enmascara lo que entra. Lo propio de acá:

- **Preguntas cerradas, una por control, en las que «Sí» es la respuesta favorable**: el llenado de la 3.1
  se responde con Sí, No o No aplica, y un «No» se lee como una debilidad del control.
- **Por ciclo de negocio**: las preguntas son del ciclo que el estudiante eligió y salen de cómo funciona
  ese proceso en la entidad (el entendimiento de la 3.2, si ya está). Sin ciclo, son del control interno de
  la entidad en su conjunto: ambiente de control, valoración de riesgos, información y comunicación y
  supervisión.
- **No repite** las preguntas que el ciclo ya tiene, en cualquier estado, ni dos veces la misma.
- **Sin el campo de «lo que dice la norma»**: una pregunta no afirma nada que haya que respaldar. La fuente
  es la del fragmento que inspira el control, o ninguna.
"""

import copy
import re
from collections.abc import Sequence
from typing import Any

from app.asuntos import recuperar_variado
from app.embeddings import Embebedor
from app.repositorio import FragmentoRecuperado, Repositorio
from app.sugerencias import (
    MAX_JUSTIFICACION,
    _texto,
    _trozos,
    citar_fuente,
    compactar,
    fragmentos_rotulados,
    raices,
    sin_etiquetas,
)

# El texto de una pregunta es TEXT de hasta 5000 en el backend; una pregunta de cuestionario cabe en una
# línea, y una más larga es casi siempre un párrafo copiado de un fragmento.
MAX_PREGUNTA = 300
MAX_CICLO = 200
MAX_ENTENDIMIENTO = 1200
MAX_EXISTENTES = 60
MAX_CONSULTAS = 6
# Una pregunta de menos letras no alcanza a nombrar un control («¿Se concilia?»).
MIN_CARACTERES_PREGUNTA = 15
# Más bajo que el de los riesgos (0,7): una pregunta tiene tres o cuatro palabras con contenido, y una sola
# distinta («cada mes» y «mensualmente») ya la dejaba por debajo.
UMBRAL_REPETIDA = 0.6

COMPONENTES_ENTIDAD = (
    "el ambiente de control, la valoración de riesgos, la información y comunicación, y la supervisión"
)

SISTEMA = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "planificar una auditoría. Redactas preguntas para el cuestionario de control interno con el que el "
    "auditor evalúa los controles de la entidad. Cada pregunta es cerrada, pregunta por un solo control y se "
    "responde con Sí, No o No aplica, de modo que «Sí» indique que el control existe y funciona y «No» "
    "señale una debilidad. Te basas en los datos del proyecto y en los fragmentos que se te entregan. "
    "Reglas: responde en español neutro y con los términos de Bolivia (nota de entrega o de recepción, no "
    "albarán); las preguntas son sobre la entidad y sus procesos, no sobre el trabajo del auditor; no "
    "repitas las preguntas que el cuestionario ya tiene; "
    "como fuente escribe solo la etiqueta de un fragmento entregado (F1, F2…), y no la escribas en ningún "
    "otro campo; los marcadores como ENTIDAD_01 son nombres ocultos a propósito: úsalos tal cual. El "
    "estudiante revisa tus sugerencias y decide si las agrega."
)

SISTEMA_SIN_NORMAS = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "planificar una auditoría. Redactas preguntas para el cuestionario de control interno con el que el "
    "auditor evalúa los controles de la entidad. Cada pregunta es cerrada, pregunta por un solo control y se "
    "responde con Sí, No o No aplica, de modo que «Sí» indique que el control existe y funciona y «No» "
    "señale una debilidad. Esta vez no hay fragmentos normativos disponibles: te basas en los datos del "
    "proyecto. Reglas: responde en español neutro y con los términos de Bolivia (nota de entrega o de "
    "recepción, no albarán); las preguntas son sobre la "
    "entidad y sus procesos, no sobre el trabajo del auditor; no repitas las preguntas que el cuestionario "
    "ya tiene; deja la fuente vacía y no nombres normas; los marcadores como ENTIDAD_01 son nombres ocultos "
    "a propósito: úsalos tal cual. El estudiante revisa tus sugerencias y decide si las agrega."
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
                    "pregunta": {"type": "string"},
                    "fuente": {"type": "string"},
                    "justificacion": {"type": "string"},
                },
                "required": ["pregunta", "fuente", "justificacion"],
            },
        }
    },
    "required": ["sugerencias"],
}


def esquema(cantidad: int) -> dict[str, Any]:
    """`ESQUEMA` con la cantidad fija, como en `asuntos.esquema`: sin ella, el modelo cortaba antes."""
    resultado = copy.deepcopy(ESQUEMA)
    resultado["properties"]["sugerencias"] |= {"minItems": cantidad, "maxItems": cantidad}
    return resultado


def consultas_de_busqueda(
    ciclo: str | None, perfil: str, entendimiento: str, adicionales: list[str] | None = None
) -> list[str]:
    """El control interno del ciclo (o de la entidad), cómo funciona el proceso y el perfil."""
    if ciclo:
        tema = compactar(ciclo)[:MAX_CICLO]
        consultas = [
            f"Controles internos del ciclo de {tema}: autorizaciones, segregación de funciones, "
            "conciliaciones, custodia física y registro oportuno",
            f"Riesgos de incorrección material en el ciclo de {tema} y controles que los mitigan",
        ]
    else:
        consultas = [
            f"Control interno de la entidad: {COMPONENTES_ENTIDAD}",
            "Ambiente de control: integridad, valores éticos, estructura organizativa y asignación de "
            "autoridad",
        ]
    consultas.extend(_trozos(entendimiento, 400)[:2])
    consultas.extend(adicionales or [])
    consultas.extend(_trozos(perfil, 400)[:1])
    return consultas[:MAX_CONSULTAS]


def recuperar_para(
    repositorio: Repositorio,
    embebedor: Embebedor,
    ciclo: str | None,
    perfil: str,
    entendimiento: str,
    top_k: int,
    adicionales: list[str] | None = None,
    excluir: Sequence[int] = (),
) -> list[FragmentoRecuperado]:
    return recuperar_variado(
        repositorio,
        embebedor,
        consultas_de_busqueda(ciclo, perfil, entendimiento, adicionales),
        top_k,
        excluir,
    )


def armar_prompt(
    ciclo: str | None,
    perfil: str,
    entendimiento: str,
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    secciones: list[str] | None = None,
) -> str:
    partes = ["PERFIL DE LA ENTIDAD:", perfil or "(sin datos)"]
    if ciclo:
        partes.append(f"\nCICLO DE NEGOCIO DEL CUESTIONARIO: {compactar(ciclo)[:MAX_CICLO]}")
        partes.append("\nCÓMO FUNCIONA EL CICLO EN LA ENTIDAD (entendimiento de la 3.2):")
        partes.append(compactar(entendimiento)[:MAX_ENTENDIMIENTO] or "(todavía no está descrito)")
    else:
        partes.append(
            "\nCUESTIONARIO GENERAL DE LA ENTIDAD (no pertenece a un ciclo): preguntas sobre "
            f"{COMPONENTES_ENTIDAD}."
        )
    partes.extend(f"\n{s}" for s in secciones or [])
    partes.append("\nFRAGMENTOS DE LA BASE DE CONOCIMIENTOS:")
    if fragmentos:
        partes.extend(fragmentos_rotulados(fragmentos))
    else:
        partes.append("(no hay: fundamenta cada pregunta en los datos del proyecto)")
    if existentes:
        partes.append("\nPREGUNTAS QUE EL CUESTIONARIO YA TIENE (no las repitas):")
        partes.extend(f"- {compactar(p)[:MAX_PREGUNTA]}" for p in existentes[:MAX_EXISTENTES])
    objeto = "de este ciclo" if ciclo else "del control interno de la entidad en su conjunto"
    partes.append(
        f"\nSugiere {maximo} preguntas distintas {objeto}, sobre los controles más importantes para esta "
        "entidad. Para cada una: pregunta (una sola oración entre signos de interrogación, cerrada, sobre un "
        "solo control, redactada de modo que «Sí» sea la respuesta favorable; por ejemplo, empieza con "
        "«¿Se…?», «¿Existe…?» o «¿Están…?»); "
        + (
            "fuente (la etiqueta del fragmento en el que se basa el control, como F1: solo la etiqueta; "
            "vacía si ninguno trata ese control); "
            if fragmentos
            else "fuente (déjala vacía: no hay fragmentos); "
        )
        + "y justificacion (una oración con tus palabras: qué riesgo de esta entidad cubre el control, y "
        "entre paréntesis de dónde sale: perfil, entendimiento del ciclo, riesgo, hallazgo u observación del "
        "revisor). Si el contexto no alcanza para fundamentar alguna, dilo en su justificación en vez de "
        "inventar datos de la entidad."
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
    vistas = [raices(p) for p in existentes]
    resultado: list[dict[str, Any]] = []
    for s in crudas:
        if not isinstance(s, dict):
            continue
        pregunta = como_pregunta(_texto(s.get("pregunta")))
        if not pregunta:
            continue
        propias = raices(pregunta)
        if any(repetida(propias, otra) for otra in vistas):
            continue
        vistas.append(propias)
        resultado.append(
            {
                "pregunta": pregunta,
                "fuente": citar_fuente(_texto(s.get("fuente")), fragmentos),
                "justificacion": sin_etiquetas(_texto(s.get("justificacion")))[:MAX_JUSTIFICACION] or None,
            }
        )
        if len(resultado) == maximo:
            break
    return resultado


def repetida(a: set[str], b: set[str]) -> bool:
    if not a or not b:
        return a == b
    return len(a & b) / len(a | b) >= UMBRAL_REPETIDA


_VINETA = re.compile(r"^\s*(?:[-•*·]|\d{1,2}[.)])\s*")


def como_pregunta(texto: str) -> str | None:
    """Una pregunta bien escrita, o None si no alcanza a serlo: sin viñetas ni etiquetas, con «¿» y «?», y
    dentro del largo. Una más larga se descarta y no se corta: media pregunta pregunta otra cosa."""
    limpio = sin_etiquetas(_VINETA.sub("", compactar(texto)))
    limpio = limpio.strip(" ¿?.;:").strip()
    if len(limpio) < MIN_CARACTERES_PREGUNTA:
        return None
    pregunta = f"¿{limpio[0].upper()}{limpio[1:]}?"
    return pregunta if len(pregunta) <= MAX_PREGUNTA else None
