"""División del texto de un documento en fragmentos para indexar.

Cada fragmento se convierte en un vector y se recupera por separado, así que dos cosas importan:

- **El tamaño.** El modelo de embeddings solo lee las primeras 128 subpalabras; lo que un fragmento tenga más
  allá no influye en su vector. Los fragmentos se cortan antes de ese límite.
- **Los cortes.** Se corta en fronteras de oración y nunca en medio de una palabra, y cada fragmento arrastra
  el final del anterior (el solapamiento), para que una idea partida en dos siga siendo recuperable entera.

**La referencia NIA de cada fragmento es la cita que verá el estudiante**, así que tiene que decir de qué
norma *es* el texto, no qué norma *menciona*. Un párrafo de la NIA 315 que dice "véase la NIA 330" es texto
de la NIA 315. Por eso solo hay dos fuentes:

1. el nombre del documento (el del archivo o el que tiene en el diccionario), si nombra una NIA: todo el
   documento es de esa norma;
2. la sección vigente, en un compendio con varias normas: el último párrafo que *empieza* por una NIA.

Si no, queda vacía y la cita es el **nombre del documento** (2026-10-08, pedido del autor: «mejor ser
transparentes»). Hasta ese día había dos reglas más —la primera NIA que mencione el fragmento y la más
citada del documento— que etiquetaban por mención: una guía de ejemplos de asuntos clave quedaba entera
como «NIA 701», y la IA la citaba como si fuera la norma.
"""

import re
from dataclasses import dataclass

_PARRAFOS = re.compile(r"\n\s*\n")
_ESPACIOS = re.compile(r"\s+")
# Fin de oración seguido de algo que empieza una nueva. No corta "art. 5" ni "1.2.3": exige un espacio y una
# mayúscula, un dígito o una apertura después.
_ORACIONES = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9«\"(¿¡])")
# «NIA 315», «NIA-ES 330», «niaes-500» y también «NIA_ES_320» (el nombre de un archivo): el guion bajo cuenta
# como separador. Hasta el 2026-10-08 no contaba, y los fragmentos de «NIA_ES_320.pdf» quedaron con la norma
# que más mencionaban (la NIA 200), que la IA citaba en lugar de la 320. Se usa también al validar las citas.
PATRON_NIA = re.compile(r"(?<![A-Za-z])NIA[\s_-]*(?:ES[\s_-]*)?(\d{3})(?!\d)", re.IGNORECASE)
_NIA = PATRON_NIA
_NIA_ENCABEZADO = re.compile(r"^\W{0,3}NIA[\s_-]*(?:ES[\s_-]*)?(\d{3})(?!\d)", re.IGNORECASE)


@dataclass(frozen=True)
class Fragmento:
    contenido: str
    nia_referencia: str | None


@dataclass(frozen=True)
class _Unidad:
    texto: str
    seccion: str | None


def fragmentar(
    texto: str, nombre_archivo: str, max_caracteres: int, solapamiento: int, titulo: str | None = None
) -> list[Fragmento]:
    if solapamiento >= max_caracteres:
        raise ValueError("el solapamiento tiene que ser menor que el tamaño del fragmento")

    nia_archivo = _nia_en(nombre_archivo) or (_nia_en(titulo) if titulo else None)

    unidades: list[_Unidad] = []
    seccion: str | None = None
    for parrafo in _parrafos(texto):
        encabezado = _NIA_ENCABEZADO.match(parrafo)
        if encabezado:
            seccion = f"NIA {encabezado.group(1)}"
        unidades.extend(_Unidad(u, seccion) for u in _unidades(parrafo, max_caracteres))

    def armar(grupo: list[_Unidad]) -> Fragmento:
        contenido = " ".join(u.texto for u in grupo)
        seccion_vigente = next((u.seccion for u in grupo if u.seccion), None)
        referencia = nia_archivo or seccion_vigente
        return Fragmento(contenido=contenido, nia_referencia=referencia)

    fragmentos: list[Fragmento] = []
    actual: list[_Unidad] = []
    for unidad in unidades:
        if actual and _largo(actual + [unidad]) > max_caracteres:
            fragmentos.append(armar(actual))
            actual = _cola(actual, solapamiento)
            # Si la cola y la unidad nueva no entran juntas, gana la unidad: el solapamiento es un plus.
            if _largo(actual + [unidad]) > max_caracteres:
                actual = []
        actual.append(unidad)
    if actual:
        fragmentos.append(armar(actual))
    return fragmentos


def titulo_de(nombre_archivo: str) -> str:
    """El título del fragmento: el nombre del archivo sin extensión, en el largo de la columna (200)."""
    base = nombre_archivo.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." in base:
        base = base.rsplit(".", 1)[0]
    return base.strip()[:200] or "Documento"


def _parrafos(texto: str) -> list[str]:
    # Dentro de un párrafo, un salto de línea suelto es casi siempre un corte de renglón del PDF,
    # no una pausa.
    return [p for p in (_ESPACIOS.sub(" ", bloque).strip() for bloque in _PARRAFOS.split(texto)) if p]


def _unidades(parrafo: str, maximo: int) -> list[str]:
    """Las oraciones del párrafo; una oración más larga que el máximo se parte por palabras."""
    unidades: list[str] = []
    for oracion in _ORACIONES.split(parrafo):
        if len(oracion) <= maximo:
            unidades.append(oracion)
            continue
        trozo: list[str] = []
        for palabra in oracion.split(" "):
            if trozo and len(" ".join(trozo + [palabra])) > maximo:
                unidades.append(" ".join(trozo))
                trozo = []
            # Una "palabra" más larga que el máximo (una URL, una cadena sin espacios) se corta a la fuerza.
            while len(palabra) > maximo:
                unidades.append(palabra[:maximo])
                palabra = palabra[maximo:]
            trozo.append(palabra)
        if trozo:
            unidades.append(" ".join(trozo))
    return [u for u in unidades if u.strip()]


def _cola(unidades: list[_Unidad], solapamiento: int) -> list[_Unidad]:
    """Las últimas unidades que caben en el solapamiento, en su orden."""
    cola: list[_Unidad] = []
    for unidad in reversed(unidades):
        if _largo([unidad] + cola) > solapamiento:
            break
        cola.insert(0, unidad)
    return cola


def _largo(unidades: list[_Unidad]) -> int:
    return len(" ".join(u.texto for u in unidades))


def _nia_en(texto: str) -> str | None:
    encontrada = _NIA.search(texto)
    return f"NIA {encontrada.group(1)}" if encontrada else None
