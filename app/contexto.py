"""El contexto del proyecto que va más allá del perfil y los cuestionarios (2026-09-29).

Lo que el equipo ya escribió en otras sub-fases y que cambia qué riesgos o procedimientos tienen sentido:

- **Materialidad (4.1)**, con las cuentas y sus saldos: un riesgo en una cuenta material pesa más, y los
  nombres de las cuentas mejoran la búsqueda en las NIA.
- **Alcance y objetivos (2.1)**: lo que está fuera del encargo no se sugiere.
- **Hallazgos**: riesgos que ya se concretaron.
- **Observaciones del revisor**: lo que el supervisor pidió considerar.
- **Muestreo (4.2)**, solo para procedimientos: la prueba que ya está diseñada.
- **Asuntos clave (5.1)**, solo para procedimientos (2026-10-08): lo que más atención pide del encargo, y lo
  que el equipo ya dijo que hará el auditor.
- **Factores de riesgo de fraude (4.3)**, desde el 2026-11-11: los que el equipo marcó como presentes, con su
  observación, y la conclusión. La NIA 240 pide considerarlos al valorar los riesgos y al responder a ellos.
- **Entendimiento de los ciclos (3.2)**, desde el 2026-11-11: cómo funciona cada proceso y qué mostró la
  prueba de recorrido; ahí se ven los controles que faltan.

Todo llega enmascarado desde el backend. Cada sección tiene su propio tope, porque el modelo lee 4.096
tokens y el perfil, los cuestionarios, los fragmentos normativos y la respuesta ya ocupan la mayor parte; un
tope por sección, y no uno global, evita que un solo bloque largo (un alcance de dos páginas) deje sin lugar
a los demás.
"""

from decimal import Decimal

from pydantic import BaseModel, Field

MAX_MATERIALIDAD = 700
MAX_ALCANCE = 700
MAX_HALLAZGOS = 800
MAX_OBSERVACIONES = 500
MAX_MUESTREO = 500
MAX_ASUNTOS_CLAVE = 700
MAX_FRAUDE = 700
MAX_ENTENDIMIENTO = 800
MAX_CUENTAS = 10


class Cuenta(BaseModel):
    cuenta: str = Field(max_length=200)
    saldo: Decimal | None = None


class Materialidad(BaseModel):
    punto_referencia: str | None = None
    moneda: str | None = None
    global_: Decimal | None = Field(default=None, alias="global")
    desempeno: Decimal | None = None
    cuentas: list[Cuenta] = Field(default_factory=list, max_length=200)


class Alcance(BaseModel):
    objetivo_principal: str | None = None
    objetivos_especificos: str | None = None
    alcance_trabajo: str | None = None
    # Desde el 2026-10-01 (pedido del Dr. Mendoza): basado en riesgos, sustantivo, de cumplimiento...
    enfoque_auditoria: str | None = None


class Observacion(BaseModel):
    subfase: str = Field(max_length=200)
    comentario: str = Field(max_length=5000)


class Muestreo(BaseModel):
    cuenta_examinada: str | None = None
    objetivo_prueba: str | None = None
    procedimiento: str | None = None
    poblacion: str | None = None
    registros_poblacion: int | None = None
    monto_poblacion: Decimal | None = None
    tamano_muestra: int | None = None


class AsuntoClave(BaseModel):
    titulo: str = Field(max_length=200)
    practica_empresa: str | None = None
    criterio_normativo: str | None = None
    respuesta_auditor: str | None = None


class FactorFraudePresente(BaseModel):
    grupo: str = Field(max_length=100)
    factor: str = Field(max_length=500)
    observacion: str | None = None


class Fraude(BaseModel):
    presentes: list[FactorFraudePresente] = Field(default_factory=list, max_length=50)
    conclusion: str | None = None


class EntendimientoCiclo(BaseModel):
    ciclo: str = Field(max_length=200)
    narrativa_proceso: str | None = None
    prueba_recorrido: str | None = None


class ContextoProyecto(BaseModel):
    materialidad: Materialidad | None = None
    alcance: Alcance | None = None
    hallazgos: list[str] = Field(default_factory=list, max_length=100)
    observaciones: list[Observacion] = Field(default_factory=list, max_length=50)
    muestreo: Muestreo | None = None
    # Desde 2026-09-30 el backend puede tener varios muestreos en 4.2 (uno por población): los manda en lista.
    # `muestreo` queda por compatibilidad: si llegan los dos, van todos.
    muestreos: list[Muestreo] = Field(default_factory=list, max_length=20)
    asuntos_clave: list[AsuntoClave] = Field(default_factory=list, max_length=30)
    fraude: Fraude | None = None
    entendimiento_ciclos: list[EntendimientoCiclo] = Field(default_factory=list, max_length=30)


def secciones(contexto: ContextoProyecto | None) -> tuple[list[str], bool]:
    """Los bloques rotulados para el prompt, cada uno dentro de su tope, y si alguno se recortó."""
    if contexto is None:
        return [], False
    bloques: list[tuple[str, str, int]] = []
    m = contexto.materialidad
    if m and (m.global_ or m.cuentas):
        lineas = []
        if m.punto_referencia:
            lineas.append(f"Punto de referencia: {_linea(m.punto_referencia)}")
        if m.global_:
            lineas.append(f"Materialidad global: {_monto(m.global_, m.moneda)}")
        if m.desempeno:
            lineas.append(f"Materialidad de desempeño: {_monto(m.desempeno, m.moneda)}")
        cuentas = cuentas_por_saldo(m)
        if cuentas:
            lineas.append("Cuentas significativas (de mayor a menor saldo):")
            lineas.extend(
                f"- {_linea(c.cuenta)}" + (f": {_monto(c.saldo, m.moneda)}" if c.saldo is not None else "")
                for c in cuentas
            )
        bloques.append(("MATERIALIDAD (4.1)", "\n".join(lineas), MAX_MATERIALIDAD))
    a = contexto.alcance
    if a and (a.objetivo_principal or a.objetivos_especificos or a.alcance_trabajo or a.enfoque_auditoria):
        partes = [
            f"{rotulo}: {_linea(valor)}"
            for rotulo, valor in (
                ("Objetivo principal", a.objetivo_principal),
                ("Objetivos específicos", a.objetivos_especificos),
                ("Alcance del trabajo", a.alcance_trabajo),
                ("Enfoque de la auditoría", a.enfoque_auditoria),
            )
            if valor and valor.strip()
        ]
        bloques.append(("ALCANCE Y OBJETIVOS DEL ENCARGO (2.1)", "\n".join(partes), MAX_ALCANCE))
    if contexto.hallazgos:
        bloques.append(
            (
                "HALLAZGOS YA REGISTRADOS",
                "\n".join(f"- {_linea(h)}" for h in contexto.hallazgos),
                MAX_HALLAZGOS,
            )
        )
    if contexto.observaciones:
        texto = "\n".join(f"- [{o.subfase}] {_linea(o.comentario)}" for o in contexto.observaciones)
        bloques.append(("OBSERVACIONES DEL REVISOR", texto, MAX_OBSERVACIONES))
    muestreos = ([contexto.muestreo] if contexto.muestreo else []) + contexto.muestreos
    descritos = []
    for mu in muestreos:
        if not (mu.cuenta_examinada or mu.procedimiento or mu.tamano_muestra):
            continue
        partes = [
            f"{rotulo}: {valor}"
            for rotulo, valor in (
                ("Cuenta examinada", _linea(mu.cuenta_examinada)),
                ("Objetivo de la prueba", _linea(mu.objetivo_prueba)),
                ("Procedimiento", _linea(mu.procedimiento)),
                ("Población", _linea(mu.poblacion)),
                ("Registros de la población", mu.registros_poblacion),
                ("Monto de la población", _monto(mu.monto_poblacion, None) if mu.monto_poblacion else None),
                ("Tamaño de la muestra", mu.tamano_muestra),
            )
            if valor
        ]
        descritos.append("\n".join(partes))
    if descritos:
        titulo = "MUESTREO YA DISEÑADO (4.2)" if len(descritos) == 1 else "MUESTREOS YA DISEÑADOS (4.2)"
        bloques.append((titulo, "\n\n".join(descritos), MAX_MUESTREO))

    if contexto.asuntos_clave:
        lineas = []
        for ac in contexto.asuntos_clave:
            lineas.append(f"- {_linea(ac.titulo)}")
            for rotulo, valor in (
                ("Lo que hace la empresa", ac.practica_empresa),
                ("Lo que dice la norma", ac.criterio_normativo),
                ("Lo que hará el auditor", ac.respuesta_auditor),
            ):
                if valor and valor.strip():
                    lineas.append(f"  {rotulo}: {_linea(valor)}")
        bloques.append(("ASUNTOS CLAVE DE AUDITORÍA (5.1)", "\n".join(lineas), MAX_ASUNTOS_CLAVE))

    f = contexto.fraude
    if f and (f.presentes or (f.conclusion and f.conclusion.strip())):
        lineas = []
        for p in f.presentes:
            lineas.append(f"- [{_linea(p.grupo)}] {_linea(p.factor)}")
            if p.observacion and p.observacion.strip():
                lineas.append(f"  Observación del equipo: {_linea(p.observacion)}")
        if not f.presentes:
            lineas.append("El equipo no identificó factores de riesgo de fraude presentes.")
        if f.conclusion and f.conclusion.strip():
            lineas.append(f"Conclusión del equipo: {_linea(f.conclusion)}")
        bloques.append(
            ("FACTORES DE RIESGO DE FRAUDE IDENTIFICADOS (NIA 240, 4.3)", "\n".join(lineas), MAX_FRAUDE)
        )

    descritos_ciclos = []
    for c in contexto.entendimiento_ciclos:
        partes = [
            f"  {rotulo}: {_linea(valor)}"
            for rotulo, valor in (
                ("Cómo funciona", c.narrativa_proceso),
                ("Prueba de recorrido", c.prueba_recorrido),
            )
            if valor and valor.strip()
        ]
        if partes:
            descritos_ciclos.append(f"- {_linea(c.ciclo)}\n" + "\n".join(partes))
    if descritos_ciclos:
        bloques.append(
            ("ENTENDIMIENTO DE LOS CICLOS DE NEGOCIO (3.2)", "\n".join(descritos_ciclos), MAX_ENTENDIMIENTO)
        )

    recortado = False
    salida = []
    for titulo, texto, tope in bloques:
        if len(texto) > tope:
            recortado = True
            texto = texto[:tope].rstrip() + " […]"
        salida.append(f"{titulo}:\n{texto}")
    return salida, recortado


def cuentas_por_saldo(m: Materialidad) -> list[Cuenta]:
    return sorted(m.cuentas, key=lambda c: c.saldo if c.saldo is not None else Decimal(-1), reverse=True)[
        :MAX_CUENTAS
    ]


def consultas(contexto: ContextoProyecto | None) -> list[str]:
    """Textos de búsqueda que agrega el contexto: las cuentas materiales son la mejor pista de qué normas
    traer (una cartera grande pide la NIA 505; un inventario grande, la 501)."""
    if contexto is None:
        return []
    salida = []
    if contexto.materialidad and contexto.materialidad.cuentas:
        nombres = ", ".join(_linea(c.cuenta) for c in cuentas_por_saldo(contexto.materialidad)[:5])
        salida.append(f"Riesgos de incorrección material en las cuentas {nombres}")
    if contexto.alcance and contexto.alcance.alcance_trabajo:
        salida.append(_linea(contexto.alcance.alcance_trabajo)[:400])
    if contexto.asuntos_clave:
        salida.append(
            "Procedimientos de auditoría para "
            + "; ".join(_linea(a.titulo) for a in contexto.asuntos_clave[:5])
        )
    # Con factores de fraude presentes, que entren los párrafos de la NIA 240 sobre su valoración y respuesta.
    if contexto.fraude and contexto.fraude.presentes:
        salida.append(
            "Riesgos de incorrección material debida a fraude y respuestas del auditor: "
            + "; ".join(_linea(p.factor) for p in contexto.fraude.presentes[:3])
        )
    return salida


def _linea(texto: str | None) -> str:
    return " ".join((texto or "").split())


def _monto(valor: Decimal | None, moneda: str | None) -> str:
    if valor is None:
        return ""
    # Formato boliviano: punto de miles, coma decimal, sin centavos (el modelo no necesita más precisión).
    entero = f"{round(valor):,}".replace(",", ".")
    simbolo = {"BOB": "Bs", "USD": "US$"}.get((moneda or "").upper(), "")
    return f"{simbolo} {entero}".strip()
