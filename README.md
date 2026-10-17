# Servicio de IA del SAD-UCB

Microservicio en Python (FastAPI) que mantiene la **base de conocimientos** de la IA —las NIA y el material del
diccionario, indexados en `pgvector`— y hace las consultas al **modelo de lenguaje**. Solo el backend lo invoca;
el usuario nunca le habla directamente.

- Backend: `sad-ucb-backend` (Spring Boot). El cliente que consume este servicio es `shared/ia/HttpIaClient`.
- Contrato y reglas de diseño: `HANDOFF.md` §7 del backend.

## Levantarlo

Necesita la base del backend (`docker compose up -d` en `sad-ucb-backend`) y, para el modelo de lenguaje,
[Ollama](https://ollama.com) con el modelo descargado (`ollama pull llama3.1:8b`).

```bash
uv sync
uv run uvicorn app.main:app --port 8000
```

Y en el backend, apuntarle: `SAD_UCB_IA_URL=http://localhost:8000`. Sin esa variable el backend responde 503 en
lo que dependa de la IA y todo lo demás sigue igual (degradación elegante).

`GET /health` dice si el servicio indexa y, aparte, si el modelo de lenguaje está disponible.

## Lo que hace hoy

| Endpoint | Qué hace |
|---|---|
| `POST /ia/documentos/{id}` | Incorpora o reindexa un documento del diccionario (PDF o Word `.docx`, parte `archivo`). Reemplaza **de forma atómica** sus fragmentos: si falla, quedan los anteriores. Responde `{"fragmentos": n}`. |
| `DELETE /ia/documentos/{id}` | Retira un documento de la base. Idempotente: `{"eliminados": 0}` si no tenía. |
| `POST /ia/extraer-texto` | El texto de un cuestionario (PDF, `.docx` o `.xlsx`), sin guardar nada. El backend lo enmascara antes de pedir sugerencias. |
| `POST /ia/sugerir-riesgos` | Punto 1 del candado: sugerencias de riesgos para 4.3 (ver abajo). No guarda nada. |
| `POST /ia/sugerir-procedimientos` | Punto 2: procedimientos del programa de auditoría (5.3; era la 5.1 hasta el 2026-09-30) para los riesgos de 4.3 (`app/procedimientos.py`). No guarda nada. |
| `GET /health` | Estado del servicio, del modelo de embeddings y del modelo de lenguaje. |

Un problema **del documento** responde 400, 413, 415 o 422 con `{"detail": "..."}` en español: el backend se lo
muestra al usuario tal cual. Cualquier otra falla, el backend la trata como "servicio de IA no disponible".

Los dos puntos del candado están implementados. Desde el 2026-09-29 reciben además un `contexto` con lo que el
equipo ya escribió (materialidad y cuentas, alcance, hallazgos, observaciones del revisor, muestreo), que
`app/contexto.py` convierte en secciones rotuladas con un tope cada una. Cada consulta deja en el log cuántos tokens
ocupó el prompt, y avisa si pasa del 80 % de la ventana: Ollama **no falla** si el prompt no entra, descarta el
comienzo en silencio. En procedimientos, cada riesgo busca por su cuenta en la base de
conocimientos, los riesgos se nombran R1, R2… en el prompt (un modelo chico copia mal los ids largos) y la aserción
se restringe a las de la NIA 315 en el propio esquema JSON. El tope hacia el modelo es de **240 s**
(`SAD_UCB_IA_LLM_TIMEOUT_SEGUNDOS`): con 120 s, una consulta de procedimientos en frío se cortaba.

### Sugerencia de riesgos (`app/sugerencias.py`)

RAG clásico con dos defensas alrededor del modelo:

1. **Lo que entra está acotado.** Perfil hasta 1.800 caracteres y cuestionarios hasta 3.600, repartidos en partes
   iguales (lo que uno corto no usa pasa a los demás). La búsqueda se hace **por trozos** del contexto —el modelo de
   embeddings solo lee 128 subpalabras— más una consulta fija sobre el tema, y trae 5 fragmentos con **máximo 2 por
   norma**, para que la NIA 315 no se lleve todos los lugares.
2. **Lo que sale se depura.** El esquema JSON garantiza la forma, no el contenido: impacto y probabilidad se llevan al
   rango 1–5 (lo que no es número queda vacío, no se inventa), los largos a los de las columnas, los riesgos
   repetidos —también dichos con otras palabras— se descartan, y **una cita a una norma que no estaba entre los
   fragmentos recuperados se borra**: la IA cita lo que el estudiante puede abrir en el diccionario.

Todo llega **ya enmascarado** desde el backend (`ENTIDAD_01`, `PERSONA_01`…): los nombres reales nunca pasan por acá.
409 si la base de conocimientos está vacía; 503 si el modelo no responde.

## Decisiones de diseño

**El proveedor del modelo de lenguaje es intercambiable.** Para la demostración se usa un modelo local con
Ollama, sin depender de una cuenta de pago; para el despliegue final, Gemini (`app/llm/gemini.py`, por la API REST,
con la salida restringida al mismo esquema JSON). Todo el acceso pasa por `app/llm/ProveedorLlm` y se elige con
`SAD_UCB_IA_LLM_PROVEEDOR` (`ollama` o `gemini`, con `SAD_UCB_IA_GEMINI_CLAVE`). Nada más del servicio cambia.

**Imagen de contenedor.** `Dockerfile` (para Cloud Run): dependencias de `uv.lock`, el modelo de embeddings
descargado al construir (un arranque en frío no lo baja) y el puerto de `PORT`.

**Los embeddings no dependen de ese proveedor, a propósito.** Vectores de modelos distintos no son comparables:
si los embeddings salieran de Ollama, pasar a Gemini obligaría a reindexar toda la base de conocimientos. Se
calculan en el propio servicio con `paraphrase-multilingual-MiniLM-L12-v2` —384 dimensiones, como exige la
columna `vector(384)`, y multilingüe porque las NIA están en español— mediante `fastembed`, que corre el mismo
modelo en ONNX sin PyTorch (unos 2 GB menos de dependencias y un contenedor mucho más liviano).

**El formato del documento se decide por su contenido**, no por el tipo MIME que declare el cliente: un `.docx`
es un ZIP y un PDF empieza por `%PDF`. Es la misma lección que dejó la carga de Excel del muestreo, donde el
mismo archivo llegaba con un MIME distinto según la máquina.

**La referencia NIA de cada fragmento es la cita que verá el estudiante**, así que dice de qué norma *es* el
texto, no qué norma *menciona*: primero el nombre del archivo, después la sección vigente en un compendio, luego
la primera NIA que nombre el fragmento. Detalle en `app/fragmentacion.py`.

## Rendimiento (RNF-02)

Medido en el equipo de la demostración —RTX 3060 Laptop de 6 GB, `llama3.1:8b`— sobre una consulta de
sugerencia de riesgos con perfil de la entidad, cuestionario de control interno y cinco fragmentos normativos
(1.549 tokens de entrada, ~600 de salida):

| Contexto | En frío | Mediana en caliente | Peor caso |
|---|---|---|---|
| 4.096 tokens | 109 s | 60 s | 65 s |
| 8.192 tokens | 88 s | 60 s | 91 s |

De ahí salen tres ajustes de la configuración por defecto:

- **Contexto de 4.096 tokens.** Con 8.192 el modelo no entra entero en la GPU, parte corre en CPU y el peor caso
  empeora de 65 s a 91 s sin mejorar la mediana.
- **Precarga al arrancar** (`SAD_UCB_IA_LLM_PRECARGAR`). En frío, 40 de los 109 s son la carga del modelo.
- **El modelo queda cargado 30 minutos** tras cada consulta (`SAD_UCB_IA_LLM_MANTENER_CARGADO`).

El cuello de botella es generar la respuesta (10–13 tokens por segundo), no leer el contexto (0,2 s): acortar lo
que se le pide al modelo es lo que más baja el tiempo.

**Si tarda el triple** (medido el 2026-10-01): la GPU de la laptop tiene 6 GB, y un navegador con aceleración por
hardware puede dejar al modelo sin lugar. Ollama lo reparte entonces entre GPU y CPU (`ollama ps` muestra, por
ejemplo, `25%/75% CPU/GPU`) y genera a unos 4,5 tokens por segundo: una sugerencia de riesgos tardó 179 s en
caliente, cerca del tope de 240 s del backend. Antes de una demostración: cerrar el navegador pesado o desactivarle
la aceleración por hardware, reiniciar Ollama y comprobar que `ollama ps` diga `100% GPU`.

Desde el mismo día las sugerencias de riesgo piden también `justificacion_nivel` (por qué ese impacto y esa
probabilidad): la salida sube de ~600 a ~800 tokens, unos 15–20 s más con el modelo entero en la GPU.

## Tests

```bash
uv run pytest -m "not integracion and not ollama"   # unitarios: sin base ni modelos
uv run pytest                                       # todos: los de integración se saltan si falta algo
```

Los de integración usan la base real (crean un documento de prueba y lo borran), el modelo de embeddings real y
Ollama. Se saltan solos si alguno no está disponible.

**CI** (`.github/workflows/ci.yaml`, en cada push y PR a `main`): `uv sync --locked`, `ruff check`,
`ruff format --check` y los tests unitarios. Los de integración no corren ahí, porque necesitan la base con el
esquema del backend, el modelo de embeddings y Ollama con GPU. Construir la imagen Docker se sumará cuando exista
el `Dockerfile` para Cloud Run.
