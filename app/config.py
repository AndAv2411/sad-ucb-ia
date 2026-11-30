"""Configuración del servicio, leída de variables de entorno con el prefijo SAD_UCB_IA_."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Configuracion(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SAD_UCB_IA_", env_file=".env", extra="ignore")

    # --- Base de datos: la misma del backend. Este servicio es el único que escribe nia_fragmento. ---
    database_url: str = "postgresql://postgres:postgres@localhost:5432/sad_ucb"

    # --- Embeddings ---
    # Independientes del proveedor del modelo de lenguaje a propósito: vectores de modelos distintos no son
    # comparables, así que si salieran del proveedor, cambiar de Ollama a Gemini obligaría a reindexar toda la
    # base de conocimientos. La columna es vector(384) y las NIA están en español: por eso este modelo
    # multilingüe de 384 dimensiones y no all-MiniLM-L6-v2, entrenado casi solo en inglés (HANDOFF.md §7).
    modelo_embeddings: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    dimension_embeddings: int = 384

    # --- Fragmentación ---
    # El modelo de embeddings lee hasta 128 subpalabras: lo que un fragmento tenga más allá no influye en su
    # vector. 500 caracteres de texto normativo en español caben en esa ventana.
    fragmento_max_caracteres: int = 500
    fragmento_solapamiento: int = 100

    # --- Documentos ---
    max_tamano_bytes: int = 25 * 1024 * 1024  # el mismo tope que el backend para cualquier archivo

    # --- Acceso (revisión del 2026-11-29, hallazgos #1, #13 y #14; ver app/guardia.py) ---
    # Token compartido con el backend (sad-ucb.ia.token allá). Vacío, el servicio no pide credenciales: solo
    # para desarrollo local escuchando en 127.0.0.1. En Cloud Run, de Secret Manager, el mismo valor en los
    # dos servicios.
    token: SecretStr = SecretStr("")
    # Swagger (/docs, /redoc) y /openapi.json: apagados, como en el backend fuera del perfil dev. Le entregan
    # a cualquiera el mapa de la API; se encienden a propósito para desarrollar.
    documentacion: bool = False

    @property
    def max_cuerpo_bytes(self) -> int:
        """El documento más grande que se admite, más 1 MB para el resto del multipart (nombre, título,
        bordes). Los JSON de las sugerencias quedan muy por debajo."""
        return self.max_tamano_bytes + 1024 * 1024

    # --- Modelo de lenguaje ---
    # "ollama" para la demostración local y "gemini" para el despliegue final; el proveedor es intercambiable
    # sin tocar el resto del servicio.
    llm_proveedor: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_modelo: str = "llama3.1:8b"
    # 4.096 tokens: medido en el equipo de la demostración (GPU de 6 GB), con 8.192 el modelo no entra entero
    # en la memoria de video, parte corre en CPU y el peor caso empeora de 65 s a 91 s (RNF-02).
    llm_contexto: int = 4096
    llm_temperatura: float = 0.2
    # Cuánto tiempo queda el modelo cargado tras una consulta. La primera consulta en frío tardó 109 s, 40 de
    # ellos solo en cargar el modelo: por eso además se precarga al arrancar.
    llm_mantener_cargado: str = "30m"
    llm_precargar: bool = True
    # Tope para la respuesta del modelo. 120 s alcanzaba para los riesgos (~60 s en caliente), pero los
    # procedimientos de 5.3 piden hasta seis sugerencias (~90 s en caliente) y, si la precarga falló, la
    # primera consulta suma ~40 s de carga: con 120 s se cortaba (2026-09-29). 240 s sigue por debajo del
    # tope del backend (sad-ucb.ia.timeout-respuesta, 5 min), que es el que tiene que cortar último.
    llm_timeout_segundos: float = 240.0

    # --- Gemini (SAD_UCB_IA_LLM_PROVEEDOR=gemini) ---
    # La clave sale de un secreto (en Cloud Run, Secret Manager montado como variable), nunca de un archivo
    # del repo. SecretStr para que no se imprima si alguien vuelca la configuración.
    gemini_clave: SecretStr = SecretStr("")
    # 3.5 Flash-Lite (2026-10-28): la familia 2.5 ya no se habilita a cuentas nuevas y la 3.1 Flash-Lite
    # se apaga en mayo de 2027; esta no tiene fecha de apagado y cuesta lo mismo que la 2.5 Flash.
    # Se cambia por variable de entorno.
    gemini_modelo: str = "gemini-3.5-flash-lite"
    # «minimal», «low», «medium» o «high»; vacío, el del modelo. «low»: un poco de razonamiento para
    # sugerir, sin encarecer de más la salida (el razonamiento se cobra como salida).
    gemini_razonamiento: str = "low"
    # Tope de la respuesta, razonamiento incluido, para acotar el costo de cada consulta: 8.192 tokens a
    # 2,50 USD por millón son 0,02 USD. Holgado frente a los 700 a 800 medidos con el modelo local.
    # 0, sin tope.
    gemini_max_salida: int = 8192
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta"
    # Tope de cada llamada a Gemini (2026-11-29). El de arriba (240 s) es la medida de Ollama en frío; Gemini
    # responde en 4 a 7 s. Con dos reintentos y sus esperas, el peor caso (3 × 90 s + 7 s) queda bajo el tope
    # del backend (5 min).
    gemini_timeout_segundos: float = 90.0
