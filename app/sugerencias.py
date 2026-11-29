"""Punto 1 del candado pedagógico: sugerencia de riesgos para la matriz de la sub-fase 4.3.

El flujo es RAG clásico —recuperar, aumentar, generar— con dos defensas alrededor del modelo de lenguaje:

1. **Lo que entra está acotado.** El modelo corre con 4.096 tokens de contexto (medido para la GPU de la
   demostración, ver README), así que el perfil y los cuestionarios se recortan con un presupuesto fijo y el
   resto del contexto queda para los fragmentos normativos y la respuesta.
2. **Lo que sale se depura.** El esquema JSON garantiza la forma, no el contenido: un 8B puede devolver un
   impacto de 7, repetir un riesgo o citar una NIA que no se le entregó. `depurar` corrige lo que se puede
   corregir y descarta lo demás, y una cita que no está entre los fragmentos recuperados se borra: la tesis
   promete que la IA cita la norma que el estudiante puede abrir en el diccionario, no una que inventó.

El servicio recibe el contexto **ya enmascarado** por el backend (ENTIDAD_01, CLIENTE_001...): los nombres
reales nunca llegan acá, y por lo tanto tampoco al proveedor del modelo de lenguaje.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.embeddings import Embebedor
from app.fragmentacion import PATRON_NIA
from app.repositorio import FragmentoRecuperado, Repositorio

# Presupuesto de caracteres (~4 por token en español). Perfil ~450 tokens, cuestionarios ~900, fragmentos
# ~5 × 150: con el prompt fijo quedan ~1.500 tokens para la respuesta, holgados para cinco sugerencias.
# Bajaron de 1.800 y 3.600 el 2026-09-29, para dejar lugar a las secciones de `contexto.py` (materialidad,
# alcance, hallazgos, observaciones) sin pasar de la ventana de 4.096 tokens.
MAX_CARACTERES_PERFIL = 2000  # 1500 hasta el 2026-11-11, cuando el perfil sumó tres apartados
MAX_CARACTERES_CUESTIONARIOS = 3000
MAX_CARACTERES_CONSULTA = 400
MAX_CONSULTAS = 8
# Cuántos fragmentos de una misma norma pueden entrar. Sin tope, la NIA 315 —la más larga y la más
# "parecida" a cualquier texto sobre riesgos— se lleva todos los lugares y el modelo no ve nada más.
MAX_FRAGMENTOS_POR_NORMA = 2

# Distancia coseno desde la que un fragmento ya no tiene que ver con la consulta y no se le entrega al modelo.
# Medido el 2026-10-08 sobre la base de desarrollo (NIA 315, 320, 330 y 500, modelo multilingüe MiniLM): las
# consultas del tema quedan entre 0,07 y 0,45; las armadas con texto del proyecto («la empresa no concilia las
# cuentas bancarias…»), hasta 0,61; las ajenas al todo («receta de cocina», «campeonato de fútbol»), desde
# 0,71. 0,65 corta lo ajeno sin perder lo del proyecto. **No detecta temas vecinos que la base no cubre**
# (una NIIF o una ley quedan entre 0,32 y 0,56): eso no se puede distinguir con distancias, y se resuelve
# con la base (B7c).
UMBRAL_DISTANCIA = 0.65

# Cuánto respaldo normativo tuvo la consulta (2026-10-08): la IA responde igual sin base, con lo del proyecto,
# y la pantalla lo avisa. `BASE_VACIA`: no hay ningún documento incorporado (o solo de otro modelo de
# embeddings); `SIN_FRAGMENTOS_RELEVANTES`: hay, pero ninguno pasó el umbral.
RESPALDO_NORMATIVO = "NORMATIVO"
RESPALDO_BASE_VACIA = "BASE_VACIA"
RESPALDO_SIN_RELEVANTES = "SIN_FRAGMENTOS_RELEVANTES"

MAX_DESCRIPCION = 500
MAX_CATEGORIA = 60  # riesgo.categoria es VARCHAR(60)
# riesgo.referencia_nia: VARCHAR(200) desde V55, para que entre el nombre de un documento del diccionario.
MAX_REFERENCIA = 200
MAX_JUSTIFICACION = 600

ETIQUETAS_PERFIL = {
    "sector_economico": "Sector económico",
    "actividad_principal": "Actividad principal",
    "estructura_propiedad": "Estructura de propiedad",
    "principales_clientes": "Principales clientes",
    "marco_regulatorio": "Marco regulatorio",
    "marco_normativo": "Marco normativo",
    "factores_economicos": "Factores económicos actuales",
    "objetivos_estrategias": "Objetivos y estrategias",
    "cumplimiento_leyes": "Cumplimiento de leyes y regulaciones (NIA 250)",
    "entorno_ti": "Entorno de tecnología de la información",
    "partes_relacionadas": "Partes relacionadas",
}

# Siempre se busca también por el tema en sí: si el perfil y los cuestionarios están casi vacíos, la
# recuperación igual trae los párrafos de valoración del riesgo en vez de lo que se parezca a "S.A.".
CONSULTA_BASE = (
    "Identificación y valoración de los riesgos de incorrección material en los estados financieros y en "
    "las afirmaciones, riesgo inherente y riesgo de control"
)

SISTEMA = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia. Sugieres "
    "riesgos de incorrección material para la matriz de riesgos de un encargo, fundamentados en los "
    "fragmentos de las Normas Internacionales de Auditoría (NIA) y de otros documentos que se te entregan. "
    "Reglas: responde en español; como fuente escribe solo la etiqueta de un fragmento entregado (F1, "
    "F2…); no escribas esas etiquetas en ningún otro campo; no repitas los riesgos ya "
    "registrados; los marcadores como ENTIDAD_01 o CLIENTE_001 son nombres ocultos a propósito: úsalos tal "
    "cual y no inventes nombres reales. Tus sugerencias las revisa el estudiante, que decide si las acepta."
)

# Sin fragmentos (2026-10-08): el modelo sugiere con lo del proyecto, sin citar. Las citas se borrarían igual
# en `citar`, pero pedirlas sin fragmentos invita a inventarlas.
SISTEMA_SIN_NORMAS = (
    "Eres un asistente de auditoría financiera que apoya a estudiantes universitarios en Bolivia. Sugieres "
    "riesgos de incorrección material para la matriz de riesgos de un encargo, fundamentados en los "
    "datos del proyecto que se te entregan. Esta vez no hay fragmentos normativos disponibles. Reglas: "
    "responde en español; no cites normas ni párrafos (deja fuente vacía); no repitas los riesgos "
    "ya registrados; los marcadores como ENTIDAD_01 o CLIENTE_001 son nombres ocultos a propósito: úsalos "
    "tal cual y no inventes nombres reales. Tus sugerencias las revisa el estudiante, que decide si las "
    "acepta."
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
                    "descripcion": {"type": "string"},
                    "categoria": {"type": "string"},
                    "impacto": {"type": "integer", "minimum": 1, "maximum": 5},
                    "probabilidad": {"type": "integer", "minimum": 1, "maximum": 5},
                    "fuente": {"type": "string"},
                    "justificacion": {"type": "string"},
                    "justificacion_nivel": {"type": "string"},
                },
                "required": [
                    "descripcion",
                    "categoria",
                    "impacto",
                    "probabilidad",
                    "justificacion_nivel",
                    "fuente",
                    "justificacion",
                ],
            },
        }
    },
    "required": ["sugerencias"],
}


@dataclass(frozen=True)
class Cuestionario:
    nombre: str
    texto: str


@dataclass(frozen=True)
class ContextoRecortado:
    perfil: str
    cuestionarios: list[Cuestionario]
    recortado: bool


def texto_del_perfil(perfil: dict[str, str | None]) -> str:
    lineas = [
        f"{etiqueta}: {compactar(perfil[clave])}"
        for clave, etiqueta in ETIQUETAS_PERFIL.items()
        if perfil.get(clave) and compactar(perfil[clave])
    ]
    return "\n".join(lineas)


def recortar(perfil: str, cuestionarios: list[Cuestionario]) -> ContextoRecortado:
    """Aplica el presupuesto. Los cuestionarios se lo reparten en partes iguales, y lo que uno corto no usa
    pasa a los demás: un cuestionario largo no deja sin lugar a los otros ciclos."""
    recortado = len(perfil) > MAX_CARACTERES_PERFIL
    perfil = perfil[:MAX_CARACTERES_PERFIL]

    pendientes = sorted(
        ((i, Cuestionario(c.nombre, _compactar_lineas(c.texto))) for i, c in enumerate(cuestionarios)),
        key=lambda par: len(par[1].texto),
    )
    restante = MAX_CARACTERES_CUESTIONARIOS
    resultado: dict[int, Cuestionario] = {}
    for posicion, (i, c) in enumerate(pendientes):
        cupo = restante // (len(pendientes) - posicion)
        if len(c.texto) > cupo:
            recortado = True
            c = Cuestionario(c.nombre, c.texto[:cupo].rstrip() + " […]")
        resultado[i] = c
        restante -= min(len(c.texto), cupo)
    return ContextoRecortado(perfil, [resultado[i] for i in sorted(resultado)], recortado)


def consultas_de_busqueda(contexto: ContextoRecortado, adicionales: list[str] | None = None) -> list[str]:
    """Textos con los que se busca en la base de conocimientos.

    No se busca con todo el contexto de una vez: el modelo de embeddings lee 128 subpalabras y el resto no
    influye en el vector. Se parte en trozos y cada uno hace su propia búsqueda; así una respuesta del
    cuestionario sobre inventarios trae normas de inventarios aunque esté al final del archivo."""
    # Las del contexto adicional (las cuentas materiales) van justo después del tema: son las más
    # específicas, y el tope de consultas podría dejarlas afuera si fueran al final.
    consultas = [CONSULTA_BASE, *(adicionales or [])]
    for texto in [contexto.perfil, *(c.texto for c in contexto.cuestionarios)]:
        consultas.extend(_trozos(texto, MAX_CARACTERES_CONSULTA))
    return consultas[:MAX_CONSULTAS]


def recuperar(
    repositorio: Repositorio,
    embebedor: Embebedor,
    consultas: list[str],
    top_k: int,
    excluir: Sequence[int] = (),
) -> list[FragmentoRecuperado]:
    """Los `top_k` fragmentos más cercanos a cualquiera de las consultas, sin repetir, con tope por norma y
    sin los que quedan más allá de `UMBRAL_DISTANCIA`."""
    mejores: dict[int, FragmentoRecuperado] = {}
    for vector in embebedor.embeber(consultas):
        for f in repositorio.buscar_similares(vector, top_k * 2, excluir):
            if f.distancia > UMBRAL_DISTANCIA:
                continue
            if f.id not in mejores or f.distancia < mejores[f.id].distancia:
                mejores[f.id] = f
    elegidos: list[FragmentoRecuperado] = []
    por_norma: dict[str, int] = {}
    for f in sorted(mejores.values(), key=lambda f: f.distancia):
        norma = referencia_de(f)
        if por_norma.get(norma, 0) >= MAX_FRAGMENTOS_POR_NORMA:
            continue
        por_norma[norma] = por_norma.get(norma, 0) + 1
        elegidos.append(f)
        if len(elegidos) == top_k:
            break
    return elegidos


def referencia_de(f: FragmentoRecuperado) -> str:
    return (f.nia_referencia or f.titulo or f"documento {f.documento_id}").strip()


def armar_prompt(
    contexto: ContextoRecortado,
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    secciones: list[str] | None = None,
    ciclos: list[str] | None = None,
) -> str:
    # Con ciclos definidos en el proyecto (los de los cuestionarios y flujogramas), el riesgo se cuelga de
    # uno de ellos: la matriz de 4.3 y su mapa de calor se leen por ciclo (pedido de auditoría, 2026-09-30).
    if ciclos:
        categoria = (
            "categoria (el ciclo del proyecto al que pertenece: copia exactamente uno de esta lista: "
            + "; ".join(ciclos[:30])
            + "; si ninguno corresponde, déjala vacía)"
        )
    else:
        categoria = (
            "categoria (el ciclo o área, por ejemplo Ingresos, Cuentas por cobrar, Inventarios, Compras, "
            "Nómina, Tesorería, Activo fijo, Deuda o Control general)"
        )
    partes = ["PERFIL DE LA ENTIDAD:", contexto.perfil or "(sin datos)"]
    partes.append("\nCUESTIONARIOS DE CONTROL INTERNO:")
    if contexto.cuestionarios:
        partes.extend(f"[{c.nombre}]\n{c.texto}" for c in contexto.cuestionarios)
    else:
        partes.append("(no se subieron cuestionarios)")
    partes.extend(f"\n{s}" for s in secciones or [])
    partes.append("\nFRAGMENTOS NORMATIVOS:")
    if fragmentos:
        partes.extend(fragmentos_rotulados(fragmentos))
    else:
        partes.append("(no hay: fundamenta cada riesgo en los datos del proyecto)")
    if existentes:
        partes.append("\nRIESGOS YA REGISTRADOS (no los repitas):")
        partes.extend(f"- {compactar(r)[:200]}" for r in existentes[:15])
    partes.append(
        f"\nSugiere {maximo} riesgos de incorrección material de esta entidad, distintos entre sí y de "
        "los ya registrados: cada uno en una cuenta o afirmación distinta. Para cada uno: "
        "descripcion (una oración concreta: qué puede estar mal y en qué cuenta o afirmación; empieza por "
        f"lo que puede estar mal, sin una fórmula repetida como «Existe riesgo de…»); {categoria}; "
        "impacto y probabilidad de 1 (muy bajo) a 5 (muy alto); justificacion_nivel (una oración: por qué "
        "ese impacto y esa probabilidad, con un dato del proyecto); "
        + (
            "fuente (la etiqueta del fragmento que lo fundamenta, como F1: el más específico para ese "
            "riesgo; uno general sobre la valoración de riesgos solo si ninguno trata el tema); "
            if fragmentos
            else "fuente (déjala vacía: no hay fragmentos normativos); "
        )
        + "y justificacion "
        "(una o dos oraciones con tus palabras, sin copiar el texto de arriba: qué dato del proyecto lo "
        "origina, y entre paréntesis de dónde sale: perfil, cuestionario, materialidad, hallazgo u "
        "observación del revisor). Da prioridad a las "
        "cuentas materiales; no sugieras riesgos de áreas fuera del alcance del encargo. Busca en todo "
        "el contexto: el perfil, cada cuestionario, el entendimiento de los ciclos, la materialidad, los "
        f"factores de fraude y los hallazgos suelen originar riesgos distintos. Da menos de {maximo} solo "
        "si no hay un dato del proyecto que origine otro; nunca inventes datos para completar."
    )
    # 2026-11-25, víspera de la evaluación con el director: con «Sugiere hasta N… Si el contexto no alcanza,
    # sugiere menos», Gemini 3.5 Flash-Lite devolvía 2 riesgos de 5 en casos con contexto de sobra.
    return "\n".join(partes)


def depurar(
    respuesta: dict[str, Any],
    fragmentos: list[FragmentoRecuperado],
    existentes: list[str],
    maximo: int,
    ciclos: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Lo que devolvió el modelo, convertido en sugerencias que el backend puede guardar tal cual.

    Con `ciclos`, la categoría queda escrita como el ciclo del proyecto con el que coincide (sin mirar tildes
    ni mayúsculas), o vacía si el modelo inventó otra: el backend la busca por nombre."""
    por_clave = {_clave(c): c for c in ciclos or []}
    crudas = respuesta.get("sugerencias")
    if not isinstance(crudas, list):
        return []
    vistas = [raices(r) for r in existentes]
    resultado: list[dict[str, Any]] = []
    for s in crudas:
        if not isinstance(s, dict):
            continue
        descripcion = sin_etiquetas(_texto(s.get("descripcion")))[:MAX_DESCRIPCION]
        propias = raices(descripcion)
        if not descripcion or any(parecidas(propias, otra) for otra in vistas):
            continue
        vistas.append(propias)
        categoria = compactar(_texto(s.get("categoria")))[:MAX_CATEGORIA]
        if ciclos:
            categoria = por_clave.get(_clave(categoria), "")
        else:
            categoria = categoria[:1].upper() + categoria[1:]
        resultado.append(
            {
                "descripcion": descripcion,
                "categoria": categoria or None,
                "impacto": _escala(s.get("impacto")),
                "probabilidad": _escala(s.get("probabilidad")),
                "referencia_nia": citar_fuente(
                    _texto(s.get("fuente") or s.get("referencia_nia")), fragmentos
                ),
                "justificacion": sin_etiquetas(_texto(s.get("justificacion")))[:MAX_JUSTIFICACION] or None,
                # Por qué ese impacto y esa probabilidad (pedido del Dr. Mendoza, 2026-10-01): el
                # estudiante la revisa y la guarda con el riesgo. Distinta de `justificacion`, que dice de
                # dónde sale el riesgo.
                "justificacion_nivel": (
                    sin_etiquetas(_texto(s.get("justificacion_nivel")))[:MAX_JUSTIFICACION] or None
                ),
            }
        )
        if len(resultado) == maximo:
            break
    return resultado


# Un riesgo repetido rara vez vuelve con las mismas palabras: "Saldos no confirmados con clientes" y
# "Confirmación de saldos con clientes no realizada" son el mismo. Se comparan las raíces de las palabras con
# contenido (sus primeras letras), y desde este parecido se considera repetido. Medido sobre respuestas reales
# del modelo (2026-09-28): esos dos dan 0,90; dos riesgos distintos con la misma coletilla ("…lo que puede
# afectar a la exactitud de las cuentas por cobrar") no pasan de 0,46.
UMBRAL_REPETIDO = 0.7
_LARGO_RAIZ = 6
_VACIAS = {
    "para",
    "como",
    "sobre",
    "entre",
    "desde",
    "hasta",
    "sin",
    "con",
    "por",
    "que",
    "del",
    "las",
    "los",
    "una",
    "uno",
    "unos",
    "unas",
    "este",
    "esta",
    "estos",
    "estas",
    "debido",
    "falta",
}


def raices(texto: str) -> set[str]:
    palabras = _clave(texto).split()
    return {p[:_LARGO_RAIZ] for p in palabras if len(p) > 3 and p not in _VACIAS}


def parecidas(a: set[str], b: set[str]) -> bool:
    if not a or not b:
        return a == b
    return len(a & b) / len(a | b) >= UMBRAL_REPETIDO


_NIA = PATRON_NIA
_ETIQUETA = re.compile(r"^\W*F\s*(\d+)\b", re.IGNORECASE)


def etiqueta_fragmento(indice: int) -> str:
    return f"F{indice + 1}"


def fragmentos_rotulados(fragmentos: list[FragmentoRecuperado]) -> list[str]:
    """Cada fragmento con su etiqueta y su fuente: «[F1 · NIA 315] …», «[F2 · Asuntos Clave …] …»."""
    return [
        f"[{etiqueta_fragmento(i)} · {referencia_de(f)}] {compactar(f.contenido)}"
        for i, f in enumerate(fragmentos)
    ]


def citar_fuente(valor: str, fragmentos: list[FragmentoRecuperado]) -> str | None:
    """La fuente de una sugerencia (2026-10-08): el modelo escribe la etiqueta del fragmento («F2») y se
    traduce a su fuente —la norma, si el documento lo es, o el nombre del documento en el diccionario—. Así
    la cita nunca dice una norma que el texto solo menciona. Si en vez de la etiqueta escribe una norma, se
    valida como antes."""
    if not valor:
        return None
    etiqueta = _ETIQUETA.match(valor.strip())
    if etiqueta:
        indice = int(etiqueta.group(1)) - 1
        if 0 <= indice < len(fragmentos):
            return referencia_de(fragmentos[indice])[:MAX_REFERENCIA]
        return None
    return citar(valor, fragmentos)


def fragmentos_citados(valor: str, fragmentos: list[FragmentoRecuperado]) -> list[FragmentoRecuperado]:
    """Los fragmentos a los que apunta la `fuente` de una sugerencia: el de la etiqueta («F2») o, si el modelo
    escribió una norma o un documento, los que tienen esa fuente. Vacío si no cita nada válido (2026-11-29:
    para comprobar «lo que dice la norma» contra lo citado, y no contra cualquier fragmento entregado)."""
    if not valor:
        return []
    etiqueta = _ETIQUETA.match(valor.strip())
    if etiqueta:
        indice = int(etiqueta.group(1)) - 1
        return [fragmentos[indice]] if 0 <= indice < len(fragmentos) else []
    referencia = citar(valor, fragmentos)
    if not referencia:
        return []
    return [f for f in fragmentos if referencia_de(f)[:MAX_REFERENCIA] == referencia]


def citar(referencia: str, fragmentos: list[FragmentoRecuperado]) -> str | None:
    """La cita del modelo, solo si corresponde a un fragmento que se le entregó, y en forma canónica.

    "NIA 315 (Revisada 2019), párrafo 12" queda en "NIA 315": el número de norma se comprueba contra lo
    recuperado; el párrafo, no se puede, y un párrafo inventado es justo el tipo de cita falsa que un
    estudiante copiaría sin mirar."""
    if not referencia:
        return None
    permitidas: set[str] = set()
    titulos: dict[str, str] = {}
    for f in fragmentos:
        for texto in (f.nia_referencia, f.titulo):
            if texto:
                permitidas.update(f"NIA {n}" for n in _NIA.findall(texto))
        if f.titulo and not _NIA.search(f.titulo):
            titulos[f.titulo.casefold()] = f.titulo
    for numero in _NIA.findall(referencia):
        if f"NIA {numero}" in permitidas:
            return f"NIA {numero}"
    for clave, titulo in titulos.items():
        if clave in referencia.casefold():
            return titulo[:MAX_REFERENCIA]
    return None


def _escala(valor: Any) -> int | None:
    """Impacto o probabilidad de 1 a 5. Un número fuera de rango se acerca al borde; lo que no es número no
    se inventa: queda vacío y el estudiante lo valora."""
    if isinstance(valor, bool):
        return None
    try:
        numero = round(float(valor))
    except (TypeError, ValueError):
        return None
    return min(5, max(1, numero))


def _texto(valor: Any) -> str:
    return valor if isinstance(valor, str) else ""


def compactar(texto: str | None) -> str:
    return re.sub(r"\s+", " ", texto or "").strip()


def sin_etiquetas(texto: str | None, prefijos: str = "F") -> str:
    """El texto sin las etiquetas internas del prompt (2026-10-31): F1 sirve para citar en el campo `fuente`,
    pero el modelo a veces la escribe en el texto («… (F4) sugieren…») y al estudiante no le dice nada. La
    instrucción del sistema lo pide, y esto lo garantiza."""
    etiqueta = rf"\b[{prefijos}]\d{{1,2}}\b"
    lista = rf"{etiqueta}(?:\s*(?:,|;|/|\by\b|\be\b)\s*{etiqueta})*"
    articulo = r"(?:(?:el|los)\s+)?(?:fragmentos?\s+)?"
    # «(F4)», «[F1, F2]», «(fragmento F3)», «[F2 · NIA 315]»: desaparecen enteras.
    limpio = re.sub(rf"\s*[(\[]\s*{articulo}{lista}(?:\s*·[^)\]]*)?\s*[)\]]", "", texto or "", flags=re.I)
    # «según F2», «, de acuerdo con el fragmento F2»: también.
    citando = rf",?\s*\b(?:según|de acuerdo con|conforme a|como indica|ver)\s+{articulo}{lista}"
    limpio = re.sub(citando, "", limpio, flags=re.I)
    # Una etiqueta suelta es parte de la oración: se nombra sin el código.
    limpio = re.sub(rf"\b{articulo}{lista}", "la fuente citada", limpio, flags=re.I).strip()
    limpio = re.sub(r"(^|[.!?]\s+)la fuente citada", lambda m: f"{m.group(1)}La fuente citada", limpio)
    return compactar(re.sub(r"\s+([,.;:])", r"\1", limpio))


def _compactar_lineas(texto: str | None) -> str:
    """Como `compactar`, pero conserva los saltos de línea: en un cuestionario, cada fila es una pregunta con
    su respuesta, y juntarlas todas en un renglón le hace más difícil al modelo saber qué respondió qué."""
    lineas = (re.sub(r"[ \t\r\f\v]+", " ", linea).strip() for linea in (texto or "").split("\n"))
    return "\n".join(linea for linea in lineas if linea)


def _clave(texto: str) -> str:
    """Para comparar descripciones: sin tildes, mayúsculas ni puntuación."""
    sin_tildes = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sin_tildes).strip()


def _trozos(texto: str, largo: int) -> list[str]:
    texto = compactar(texto)
    trozos = []
    while texto:
        if len(texto) <= largo:
            trozos.append(texto)
            break
        corte = texto.rfind(" ", 0, largo)
        corte = corte if corte > largo // 2 else largo
        trozos.append(texto[:corte])
        texto = texto[corte:].strip()
    return trozos
