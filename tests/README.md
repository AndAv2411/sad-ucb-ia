# Pruebas del servicio de IA

Separadas por tipo. `conftest.py`, en esta carpeta, tiene los dobles y utilidades que comparten las dos.

| Carpeta | Tipo | Qué prueba |
|---|---|---|
| `unitarias/` | Unitarias | 11 archivos. Sin base de datos ni modelos, con dobles (`RepositorioFalso`, `EmbebedorFalso`, los clientes de Ollama y Gemini con respuestas fijas): la API, la extracción de texto de PDF, Word y Excel, la fragmentación, el contexto que se arma para el modelo y las sugerencias de riesgos, procedimientos, asuntos clave y preguntas de control interno (lo que se acepta, se descarta o se cita). |
| `integracion/` | Integración | `test_integracion.py`: con PostgreSQL + pgvector y Ollama de verdad (marcas `integracion` y `ollama`); se saltan si no están. |

```
uv run pytest -m "not integracion and not ollama"   # unitarias (lo que corre la CI)
uv run pytest                                        # todas
```
