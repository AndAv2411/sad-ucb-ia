"""Punto 2 del candado pedagógico: procedimientos del programa de auditoría (5.3) para los riesgos de 4.3.

Mismo esquema que `sugerencias.py` —recuperar, aumentar, generar, depurar— y las mismas defensas.
Lo propio de acá:

- **Cada riesgo busca por su cuenta** en la base de conocimientos, más una consulta fija sobre la
  respuesta del auditor a los riesgos valorados (NIA 330): así un riesgo de inventarios trae la NIA 501
  si está indexada.
- **Los riesgos se nombran R1, R2…** en el prompt y no por su id de la base: un modelo chico confunde ids
  largos y un "R2" se lee y se copia sin error. El servicio traduce de vuelta; lo que no responde a un
  riesgo enviado se descarta.
- **La aserción es un valor cerrado** (las de la NIA 315) y se restringe en el propio esquema JSON. Si aun
  así llega otra cosa, queda vacía: el estudiante la elige.
- **Ciclo o cuenta** (B7 del Dr. Mendoza, 2026-10-06): en el programa, cada procedimiento va en un
  ciclo o en una cuenta, uno de los dos. El ciclo sale del riesgo (su `categoria`); para un riesgo
  **sin ciclo** se le pide al modelo la cuenta contable que examina el procedimiento. Si no la da,
  queda vacía y el estudiante la escribe.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.embeddings import Embebedor
from app.repositorio import FragmentoRecuperado, Repositorio
from app.sugerencias import (
    MAX_JUSTIFICACION,
    citar_fuente,
    compactar,
    fragmentos_rotulados,
    parecidas,
    raices,
    recuperar,
    sin_etiquetas,
)

ASERCIONES = [
    "EXISTENCIA",
    "OCURRENCIA",
    "INTEGRIDAD",
    "EXACTITUD",
    "VALORACION",
    "CORTE",
    "CLASIFICACION",
    "DERECHOS_OBLIGACIONES",
    "PRESENTACION",
]

MAX_PROCEDIMIENTO = 1000
# El largo de `procedimiento_auditoria.cuenta` (V52).
MAX_CUENTA = 200
MAX_DESCRIPCION_RIESGO = 300

CONSULTA_BASE = (
    "Procedimientos de auditoría posteriores para responder a los riesgos valorados de incorrección "
    "material: pruebas de controles y procedimientos sustantivos, naturaleza, momento de realización "
    "y extensión"
)

SISTEMA = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "armar el programa de auditoría. Para cada riesgo de incorrección material propones "
    "procedimientos de auditoría concretos que respondan a ese riesgo, fundamentados en los "
    "fragmentos de las Normas Internacionales de Auditoría (NIA) y de otros documentos que se te "
    "entregan. Reglas: responde en español; como fuente escribe solo la etiqueta de un fragmento "
    "entregado (F1, F2…); no escribas esas etiquetas, ni las de los riesgos (R1, R2…), en otros campos de "
    "texto; no repitas los "
    "procedimientos que el programa ya tiene; los marcadores como ENTIDAD_01 son nombres ocultos a "
    "propósito: úsalos tal cual. El estudiante revisa tus sugerencias y decide si las acepta."
)

# Sin fragmentos (2026-10-08), igual que en las sugerencias de riesgo.
SISTEMA_SIN_NORMAS = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia a "
    "armar el programa de auditoría. Para cada riesgo de incorrección material propones "
    "procedimientos de auditoría concretos que respondan a ese riesgo, fundamentados en los datos del "
    "proyecto que se te entregan. Esta vez no hay fragmentos normativos disponibles. Reglas: responde en "
    "español; no cites normas (deja fuente vacía); no repitas los procedimientos que el programa "
    "ya tiene; los marcadores como ENTIDAD_01 son nombres ocultos a propósito: úsalos tal cual. El "
    "estudiante revisa tus sugerencias y decide si las acepta."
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
                    "riesgo": {"type": "string"},
                    "procedimiento": {"type": "string"},
                    "asercion": {"type": "string", "enum": ASERCIONES},
                    # No es obligatoria: solo se pide para los riesgos sin ciclo.
                    "cuenta": {"type": "string"},
                    "fuente": {"type": "string"},
                    "justificacion": {"type": "string"},
                },
                "required": ["riesgo", "procedimiento", "asercion", "fuente", "justificacion"],
            },
        }
    },
    "required": ["sugerencias"],
}


@dataclass(frozen=True)
class RiesgoEntrada:
    id: int
    descripcion: str
    categoria: str | None
    nivel: str | None
    # Lo que el equipo ya decidió sobre el riesgo en 4.3 (2026-09-29). La detección aceptada es la que más
    # cambia el procedimiento: baja pide evidencia más persuasiva (pruebas de detalle, confirmaciones).
    deteccion: str | None = None
    estrategia: str | None = None
    comentarios: str | None = None


def etiqueta(indice: int) -> str:
    return f"R{indice + 1}"


def consultas_de_busqueda(riesgos: list[RiesgoEntrada], adicionales: list[str] | None = None) -> list[str]:
    consultas = [CONSULTA_BASE, *(adicionales or [])]
    for r in riesgos:
        texto = compactar(r.descripcion)[:MAX_DESCRIPCION_RIESGO]
        consultas.append(f"{r.categoria}: {texto}" if r.categoria else texto)
    return consultas


def recuperar_para(
    repositorio: Repositorio,
    embebedor: Embebedor,
    riesgos: list[RiesgoEntrada],
    top_k: int,
    adicionales: list[str] | None = None,
    excluir: Sequence[int] = (),
) -> list[FragmentoRecuperado]:
    return recuperar(repositorio, embebedor, consultas_de_busqueda(riesgos, adicionales), top_k, excluir)


def armar_prompt(
    riesgos: list[RiesgoEntrada],
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    por_riesgo: int,
    secciones: list[str] | None = None,
) -> str:
    partes = ["RIESGOS EVALUADOS (matriz de riesgos):"]
    for i, r in enumerate(riesgos):
        detalles = ", ".join(
            x
            for x in (
                r.categoria,
                f"nivel {r.nivel.lower()}" if r.nivel else None,
                f"detección aceptada {r.deteccion.lower()}" if r.deteccion else None,
            )
            if x
        )
        descripcion = compactar(r.descripcion)[:MAX_DESCRIPCION_RIESGO]
        sin_ciclo = "" if r.categoria else " [sin ciclo: indica la cuenta]"
        partes.append(f"[{etiqueta(i)}] {descripcion}" + (f" ({detalles})" if detalles else "") + sin_ciclo)
        if r.estrategia:
            partes.append(f"    Estrategia de auditoría: {compactar(r.estrategia)[:MAX_DESCRIPCION_RIESGO]}")
        if r.comentarios:
            partes.append(f"    Comentarios: {compactar(r.comentarios)[:MAX_DESCRIPCION_RIESGO]}")
    partes.extend(f"\n{s}" for s in secciones or [])
    partes.append("\nFRAGMENTOS NORMATIVOS:")
    if fragmentos:
        partes.extend(fragmentos_rotulados(fragmentos))
    else:
        partes.append("(no hay: fundamenta cada procedimiento en los datos del proyecto)")
    if existentes:
        partes.append("\nPROCEDIMIENTOS QUE EL PROGRAMA YA TIENE (no los repitas):")
        partes.extend(f"- {compactar(p)[:200]}" for p in existentes[:20])
    partes.append(
        f"\nPropón hasta {maximo} procedimientos en total, como máximo {por_riesgo} por riesgo, "
        "empezando por R1. Para cada uno: riesgo (la etiqueta, por ejemplo R1); procedimiento (una "
        "instrucción concreta que un auditor pueda ejecutar: qué revisar, sobre qué documentos o saldos, "
        f"a qué fecha); asercion (una de: {', '.join(ASERCIONES)}); cuenta (solo para los riesgos marcados "
        "«sin ciclo»: la cuenta contable de los estados financieros que examina el procedimiento, con su "
        "nombre usual y sin código); "
        + (
            "fuente (la etiqueta del fragmento que lo respalda, como F1); "
            if fragmentos
            else "fuente (déjala vacía: no hay fragmentos normativos); "
        )
        + "y justificacion (una oración con tus palabras, "
        "sin copiar el texto de arriba: por qué ese procedimiento responde a ese riesgo). Cuanto mayor "
        "sea el nivel del riesgo, más persuasiva tiene que ser la evidencia que obtenga el procedimiento, y "
        "cuanto más baja la detección aceptada, "
        "más extensas las pruebas sustantivas. Si hay materialidad de desempeño o un muestreo ya diseñado, "
        "úsalos para fijar umbrales o extensión."
    )
    return "\n".join(partes)


def depurar(
    respuesta: dict[str, Any],
    riesgos: list[RiesgoEntrada],
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    por_riesgo: int,
) -> list[dict[str, Any]]:
    crudas = respuesta.get("sugerencias")
    if not isinstance(crudas, list):
        return []
    por_etiqueta = {etiqueta(i): r for i, r in enumerate(riesgos)}
    vistas = [raices(p) for p in existentes]
    cuantas: dict[int, int] = {}
    resultado: list[dict[str, Any]] = []
    for s in crudas:
        if not isinstance(s, dict):
            continue
        riesgo = por_etiqueta.get(compactar(str(s.get("riesgo", ""))).upper().strip("[]"))
        crudo = s.get("procedimiento") if isinstance(s.get("procedimiento"), str) else ""
        texto = sin_etiquetas(crudo, "FR")
        texto = texto[:MAX_PROCEDIMIENTO]
        if riesgo is None or not texto or cuantas.get(riesgo.id, 0) >= por_riesgo:
            continue
        propias = raices(texto)
        if any(parecidas(propias, otra) for otra in vistas):
            continue
        vistas.append(propias)
        cuantas[riesgo.id] = cuantas.get(riesgo.id, 0) + 1
        asercion = s.get("asercion")
        justificacion = s.get("justificacion") if isinstance(s.get("justificacion"), str) else ""
        fuente = s.get("fuente") or s.get("referencia_nia")
        referencia = fuente if isinstance(fuente, str) else ""
        # La cuenta solo vale para un riesgo sin ciclo: con ciclo, el procedimiento va en el ciclo del riesgo.
        cuenta = s.get("cuenta") if isinstance(s.get("cuenta"), str) and not riesgo.categoria else ""
        resultado.append(
            {
                "riesgo_id": riesgo.id,
                "procedimiento": texto,
                "asercion": asercion if asercion in ASERCIONES else None,
                "cuenta": compactar(cuenta)[:MAX_CUENTA] or None,
                "referencia_nia": citar_fuente(referencia, fragmentos),
                "justificacion": sin_etiquetas(justificacion, "FR")[:MAX_JUSTIFICACION] or None,
            }
        )
        if len(resultado) == maximo:
            break
    return resultado
