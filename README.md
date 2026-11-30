# Servicio de IA del SAD-UCB

Microservicio en Python 3.12 (FastAPI, gestionado con **uv**) que mantiene la **base de conocimientos** de la IA
(las NIA y el material del diccionario, indexados en `pgvector`) y hace las consultas al **modelo de lenguaje**:
Gemini (`gemini-3.5-flash-lite`) en el despliegue y Ollama (`llama3.1:8b`) en local. Solo el backend lo invoca: el
usuario nunca le habla directamente.

- Backend: `sad-ucb-backend` (Spring Boot). El cliente que consume este servicio es `shared/ia/HttpIaClient`.
- Frontend: `sad-ucb-frontend` (Vue 3), donde el estudiante ve las sugerencias y decide.

## Levantarlo

Necesita la base del backend (`docker compose up -d` en `sad-ucb-backend`) y un modelo de lenguaje.

```bash
uv sync
uv run uvicorn app.main:app --port 8000
```

- **Con Ollama** (por defecto): [Ollama](https://ollama.com) corriendo con el modelo descargado
  (`ollama pull llama3.1:8b`).
- **Con Gemini**: `SAD_UCB_IA_LLM_PROVEEDOR=gemini` y la clave en `SAD_UCB_IA_GEMINI_CLAVE`. La clave nunca va en el
  repositorio.

En el backend, apuntarle con `SAD_UCB_IA_URL=http://localhost:8000`. Sin esa variable, el backend responde 503 en
lo que dependa de la IA y todo lo demás sigue igual (degradación elegante).

`GET /health` dice si el servicio indexa y, aparte, si el modelo de lenguaje está disponible.

## Endpoints

| Endpoint | Qué hace |
|---|---|
| `POST /ia/documentos/{id}` | Incorpora o reindexa un documento del diccionario (PDF o Word `.docx`, parte `archivo`, y su `titulo` en el diccionario). Reemplaza **de forma atómica** sus fragmentos: si falla, quedan los anteriores. Responde `{"fragmentos": n}`. |
| `DELETE /ia/documentos/{id}` | Retira un documento de la base. Idempotente: `{"eliminados": 0}` si no tenía. |
| `GET /ia/base` | Cuántos documentos y fragmentos hay, y cuántos quedaron de otro modelo de embeddings. |
| `POST /ia/extraer-texto` | El texto de un cuestionario (PDF, `.docx` o `.xlsx`), sin guardar nada. El backend lo enmascara antes de pedir sugerencias. |
| `POST /ia/sugerir-riesgos` | Riesgos de incorrección material para la matriz de la 4.3 (`app/sugerencias.py`). |
| `POST /ia/sugerir-asuntos-clave` | Asuntos clave de auditoría para la 5.1 (`app/asuntos.py`). |
| `POST /ia/sugerir-procedimientos` | Procedimientos del programa de auditoría de la 5.3 para los riesgos de la 4.3 (`app/procedimientos.py`). |
| `POST /ia/sugerir-preguntas-control` | Preguntas para el cuestionario de control interno de la 3.1, por ciclo o de la entidad (`app/preguntas.py`). |
| `GET /health` | Estado del servicio, del modelo de embeddings y del modelo de lenguaje. |

Ninguna sugerencia se guarda: el servicio responde y el backend registra la consulta. El usuario decide qué
acepta, y aceptar exige una justificación escrita (lo valida el backend).

**Errores.** Un problema **del documento** responde 400, 413, 415 o 422 con `{"detail": "..."}` en español, y el
backend se lo muestra al usuario tal cual. Cualquier otra falla, el backend la trata como «servicio de IA no
disponible».
- Un archivo dañado nunca da 500: todo lo que puede fallar al leerlo es 400.
- Es 413 un `.docx` o `.xlsx` que al descomprimirse pasaría de 100 MB (se mira en el índice del ZIP antes de abrirlo)
  o un texto de más de 5 millones de caracteres.
- Un PDF cifrado solo con contraseña de propietario se lee. Es 422 el que pide contraseña para abrirse.

## Cómo sugiere

Las tres sugerencias siguen el mismo esquema RAG, con defensas a la entrada y a la salida del modelo.

**Lo que entra está acotado.** Cada consulta recibe un `contexto` con lo que el equipo ya escribió: perfil de la
entidad, cuestionarios, materialidad y cuentas, alcance, hallazgos, factores de fraude, observaciones del revisor y
muestreo. `app/contexto.py` lo convierte en secciones rotuladas, con un tope cada una. La búsqueda en la base se hace
**por trozos** del contexto (el modelo de embeddings solo lee 128 subpalabras) y trae como máximo 2 fragmentos por
norma, para que una sola no se lleve todos los lugares. Los documentos que el administrador limitó a otros usos
llegan en `excluir_documentos` y no se buscan. Cada consulta registra cuántos tokens ocupó el prompt, porque Ollama
**no falla** si el prompt no entra en la ventana: descarta el comienzo en silencio.

**Todo llega ya enmascarado** desde el backend (`ENTIDAD_01`, `PERSONA_01`…): los nombres reales nunca pasan por
acá.

**Lo que sale se depura.** El esquema JSON garantiza la forma, no el contenido:
- Impacto y probabilidad se llevan al rango 1–5; lo que no es número queda vacío, no se inventa.
- Los largos se ajustan a los de las columnas.
- Las sugerencias repetidas, también dichas con otras palabras, se descartan.
- En los procedimientos, los riesgos se nombran R1, R2… (un modelo chico copia mal los ids largos) y la aserción se
  restringe a las de la NIA 315.

**La cita es la fuente real.** Cada fragmento va rotulado en el prompt («[F1 · NIA 315]») y el modelo cita la
etiqueta. El servicio la traduce a la norma, si el documento lo es, o al nombre del documento en el diccionario.
**Una cita a un fragmento que no se recuperó se borra**: la IA cita solo lo que el estudiante puede abrir. La
etiqueta dice de qué documento *es* el fragmento, nunca qué norma *menciona* (`app/fragmentacion.py`).

**Lo que dice la norma (5.1).** En los asuntos clave, el criterio normativo se valida sin el modelo: las normas que
nombra tienen que estar en el **fragmento citado como fuente**. Si no están, o si no hay fuente, el criterio queda
vacío.

**Sin base de conocimientos** la sugerencia igual responde, sin citas, y lo dice en `respaldo` (`BASE_VACIA`, o
`SIN_FRAGMENTOS_RELEVANTES` si ningún fragmento pasa el umbral de distancia). El frontend lo advierte.

## Decisiones de diseño

**El proveedor del modelo de lenguaje es intercambiable.** Todo el acceso pasa por `app/llm/ProveedorLlm` y se elige
con `SAD_UCB_IA_LLM_PROVEEDOR` (`ollama` o `gemini`). Gemini se usa por la API REST, con la salida restringida al
mismo esquema JSON. Ante un 5xx pasajero o una conexión que no se abrió, reintenta dos veces (a los 2 y 5 s); nunca
lo hace ante un 4xx. Un 429 se registra como cuota agotada.

**Los embeddings no dependen de ese proveedor, a propósito.** Vectores de modelos distintos no son comparables:
si los embeddings salieran del proveedor, cambiarlo obligaría a reindexar toda la base. Se calculan en el propio
servicio con `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones, como la columna `vector(384)`, y multilingüe
porque las NIA están en español) mediante `fastembed`, que corre el modelo en ONNX sin PyTorch. Cada fragmento guarda
de qué modelo salió, y la búsqueda solo usa los del modelo actual.

**El formato del documento se decide por su contenido**, no por el tipo MIME que declare el cliente: un `.docx` es un
ZIP y un PDF empieza por `%PDF`. El mismo archivo puede llegar con un MIME distinto según la máquina.

**Imagen de contenedor.** `Dockerfile` (para Cloud Run): dependencias de `uv.lock`, el modelo de embeddings
descargado al construir (un arranque en frío no lo baja) y el puerto de `PORT`.

## Configuración

Variables con prefijo `SAD_UCB_IA_` (`app/config.py`):

| Variable | Por defecto |
|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/sad_ucb` (la base local del backend) |
| `LLM_PROVEEDOR` | `ollama` (o `gemini`) |
| `OLLAMA_URL` / `OLLAMA_MODELO` | `http://localhost:11434` / `llama3.1:8b` |
| `LLM_CONTEXTO` / `LLM_TEMPERATURA` | 4.096 tokens / 0,2 |
| `LLM_TIMEOUT_SEGUNDOS` | 240 (Ollama; con 120 se cortaba una consulta en frío) |
| `LLM_PRECARGAR` / `LLM_MANTENER_CARGADO` | precargar el modelo local al arrancar / dejarlo cargado 30 min |
| `GEMINI_CLAVE` | — |
| `GEMINI_MODELO` / `GEMINI_RAZONAMIENTO` | `gemini-3.5-flash-lite` / `low` |
| `GEMINI_MAX_SALIDA` / `GEMINI_TIMEOUT_SEGUNDOS` | 8.192 tokens / 90 s por llamada |

| `TOKEN` | vacío: no se piden credenciales (solo en local, escuchando en `127.0.0.1`) |
| `DOCUMENTACION` | `false`: `/docs`, `/redoc` y `/openapi.json` apagados |

**Acceso** (revisión del 2026-11-29, `app/guardia.py`). Con `SAD_UCB_IA_TOKEN`, toda petición salvo `/health` tiene
que traer `Authorization: Bearer <token>` (401 si no); el backend lo manda con `SAD_UCB_IA_TOKEN`, el mismo valor. Sin
token el servicio atiende a cualquiera y lo avisa al arrancar: **en Cloud Run el token es obligatorio**, desde Secret
Manager en los dos servicios. Ninguna petición puede pasar de 26 MB (el documento más grande, 25 MB, y 1 MB de margen):
413 por el `Content-Length` o al pasarse mientras llega por partes.

## Rendimiento (RNF-02)

**Gemini:** de 4 a 7 s por consulta.

**Ollama** en el equipo de la demostración (RTX 3060 Laptop de 6 GB, `llama3.1:8b`), con una sugerencia de riesgos
de 1.549 tokens de entrada y ~600 de salida:

| Contexto | En frío | Mediana en caliente | Peor caso |
|---|---|---|---|
| 4.096 tokens | 109 s | 60 s | 65 s |
| 8.192 tokens | 88 s | 60 s | 91 s |

De ahí salen la ventana de 4.096 tokens, la precarga al arrancar (en frío, 40 de los 109 s son la carga del modelo)
y dejarlo cargado 30 minutos. El cuello de botella es generar la respuesta (10–13 tokens por segundo), no leer el
contexto.

**Si tarda el triple**: la GPU tiene 6 GB, y un navegador con aceleración por hardware puede dejar al modelo sin
lugar. Ollama lo reparte entonces entre GPU y CPU (`ollama ps` muestra, por ejemplo, `25%/75% CPU/GPU`) y genera a
unos 4,5 tokens por segundo. Antes de una demostración: cerrar el navegador pesado, reiniciar Ollama y comprobar que
`ollama ps` diga `100% GPU`.

## Tests

Están por tipo (ver [`tests/README.md`](tests/README.md)): `tests/unitarias/`, con dobles de la base y del modelo, y
`tests/integracion/`, con Postgres + pgvector, el modelo de embeddings y Ollama reales.

```bash
uv run ruff check app tests
uv run ruff format --check app tests
uv run pytest -m "not integracion and not ollama"   # unitarios: sin base ni modelos
uv run pytest                                       # todos: los de integración se saltan si falta algo
```

**247 tests** (238 unitarios y 9 de integración). Los de integración crean un documento de prueba en la base real y
lo borran.

**CI** (`.github/workflows/ci.yaml`, en cada push y PR a `main`): `uv sync --locked`, `ruff check`,
`ruff format --check` y los tests unitarios. Los de integración no corren ahí, porque necesitan la base con el
esquema del backend, el modelo de embeddings y Ollama con GPU. La imagen Docker todavía no se construye en la CI.
