# Sesión 04 · Criterios de aceptación

Rama `estimador-sesion04`. Enunciado: [enunciado.md](enunciado.md). Referencia del curso: ramas `session_4` (ejercicio resuelto) y `session_4_live` (tras la clase) de `external/ai-engineering`, revisadas el 2026-12-12 y, para la parte de la clase, el 2026-12-17.

Estados: ✅ cumplido · ⏳ pendiente · 🎓 aplazado a la clase en vivo.

## Del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| E1 | Contrato tipado con Pydantic v2: `ProjectType`, `DetailLevel`, `OutputFormat`, `EstimationRequest` (`description` de 20 a 2000 caracteres y los tres enums) y `EstimationResponse` (`text`, `prompt_version`) | ✅ | `app/schemas/estimation.py`; `tests/test_schemas.py`, `test_rejects_a_request_outside_the_contract`, `test_the_openapi_document_lists_the_choices_of_each_field`. La respuesta lleva además las métricas de la llamada (A2) |
| E2 | El cliente Streamlit es un formulario (`st.form`) que produce un `EstimationRequest` y lo envía a la API; ya no es un chat | ✅ | `streamlit_app.py`; `test_it_starts_with_an_empty_form_and_no_chat`, `test_a_submitted_form_gets_an_estimation`, `test_the_form_offers_exactly_the_choices_of_the_contract`, `test_the_form_builds_a_request_the_api_accepts`. En un Chromium real, con Playwright: `e2e/test_formulario.py` (6 tests); capturas y GIF en `docs/capturas/`, incrustados en el README |
| E3 | Estructura `app/prompts/loader.py` y `app/prompts/estimation/v1/{system,user,examples}.j2` | ✅ | `app/prompts/loader.py` y `app/prompts/estimation/v1/`, con `examples.json` además de las tres plantillas |
| E4 | `system.j2`: rol, instrucciones generales, bloque condicional por `output_format`, bloque condicional por `detail_level`, e incluye `examples.j2` con `{% include %}` | ✅ | `test_the_system_message_asks_for_the_requested_layout_only`, `test_only_a_detailed_estimation_lists_the_assumptions_per_phase`, `test_the_system_message_includes_the_examples`; además, un bloque por `project_type` |
| E5 | `user.j2` envuelve la descripción del proyecto en `<project_description>` | ✅ | `test_the_description_travels_verbatim_inside_its_block` |
| E6 | `examples.j2`: dos o tres ejemplos few-shot de estimaciones bien formadas, de proyectos propios | ✅ | Tres proyectos propios en `v1/examples.json`; `test_the_system_message_includes_the_examples` |
| E7 | `render_estimation_prompt(request, version="v1") -> tuple[str, str]`, con `Environment` de Jinja2, `StrictUndefined`, `trim_blocks=True` y `lstrip_blocks=True`; cambiar de versión no toca el resto del código | ✅ | `test_v1_is_the_default_version`, `test_an_unknown_version_is_an_error_that_names_the_known_ones`, `test_a_variable_the_render_does_not_get_fails_instead_of_rendering_empty` |
| E8 | `POST /estimate` acepta un `EstimationRequest`, renderiza el prompt con el loader, llama al modelo con `system` y `user` en mensajes separados y devuelve `text` y `prompt_version` | ✅ | `test_returns_the_estimation_and_the_version_of_its_prompt`, `test_the_prompt_travels_as_a_system_and_a_user_message`, `test_the_description_is_only_in_the_user_message`. Comprobado contra OpenAI con los tres formatos |
| E9 | El wrapper de la sesión 03 se mantiene: siguen funcionando el respaldo, la cache de coincidencia exacta, el streaming y la traza `llm_call` | ✅ | `tests/test_llm_wrapper.py`, `tests/test_cache.py` (`test_a_change_of_any_choice_calls_the_model_again`), `tests/test_estimate_stream.py`; el wrapper no se ha tocado |
| E10 | Tests del template, sin llamar a ninguna API: la descripción aparece literal dentro de `<project_description>`; la palabra clave de `phases_table` está con ese formato y no con `narrative`; la instrucción de listar asunciones por fase está con `detailed` y no con `summary` | ✅ | `tests/prompts/test_estimation_v1.py`: 61 tests en menos de un segundo; entre ellos `test_phases_table_is_named_when_requested_and_not_in_a_narrative` y `test_every_combination_of_choices_renders_clean` (las 36 combinaciones) |
| E11 | README actualizado: cómo se levanta y cómo se ejecutan los tests | ✅ | Secciones Uso, Formulario, Prompts en plantillas versionadas y Tests del README, con los diagramas al día |

## Bonus del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| B1 | Versionado real: un `v2/` con una variación deliberada del prompt, y el endpoint acepta `?prompt_version=v2` | ✅ | `app/prompts/estimation/v2/` (tono conservador y otros dos ejemplos); `tests/prompts/test_versions.py`, `test_the_prompt_version_is_chosen_in_the_query`, `test_an_unknown_prompt_version_is_rejected_before_any_call`, `test_another_version_of_the_prompt_calls_the_model_again`, `test_the_form_can_ask_for_another_version_of_the_prompt` |
| B2 | `reference_projects: list[ReferenceProject] \| None` en el schema, recorrido en el template con `{% for %}` cuando está presente | ✅ | `ReferenceProject` en `app/schemas/estimation.py` y el `{% for %}` de `user.j2` en las dos versiones; `test_reference_projects_are_listed_in_the_user_message`, `test_without_reference_projects_the_block_is_not_rendered`, `test_reference_projects_reach_the_model_in_the_user_message`. Solo por la API: el formulario no los pide |
| B3 | El loader emite con structlog un evento por render, con la versión del prompt y un hash del contenido | ✅ | Evento `prompt_rendered` con versión y huella de cada mensaje; `test_every_render_logs_the_version_and_a_fingerprint_of_each_message`, `test_the_fingerprints_tell_which_message_changed` |

## Acordados además

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| A1 | Los ejemplos few-shot se escriben en el formato de salida que pide la petición, para que el modelo no mezcle el formato de los ejemplos con el de las instrucciones (pasaba en la sesión 03) | ✅ | `test_the_examples_come_in_the_requested_layout`, `test_the_examples_are_priced_at_the_rates_the_prompt_gives` |
| A2 | Lo que la API ya daba en la sesión 03 sigue en la respuesta: modelo, proveedor, `finish_reason`, tokens, latencia, `cost_usd` y `cache_hit`; presupuesto diario y `GET /api/v1/usage` | ✅ | `test_the_response_reports_what_the_call_cost`, `tests/test_budget.py`, `tests/test_budget_api.py` |
| A3 | El formulario sigue mostrando la respuesta en streaming (`POST /api/v1/estimate/stream`) y el panel lateral, el prompt que se envía | ✅ | `test_streams_the_estimation_as_token_events_and_ends_with_done`, `test_after_a_request_the_sidebar_shows_the_system_prompt_that_was_sent`, `test_the_sidebar_shows_the_metrics_of_the_last_call` |

| A4 | Tests en un navegador real (Playwright, por CDP), con capturas y vídeo de la interfaz, que es el entregable opcional del enunciado | ✅ | `uv run pytest e2e`; job `e2e` en GitHub Actions |

## De la clase en vivo

El enunciado los reservaba para el directo. Hechos el 2026-12-17, a la vista de `session_4_live`:

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| V1 | Salida estructurada: forzar JSON en la respuesta del modelo, validarlo y volver a preguntar si no cumple | ✅ | `app/schemas/result.py`, `app/render.py`, `_ask` en `app/services/llm_service.py`; `tests/test_result.py`, `tests/test_render.py`, `tests/test_structured_output.py`. Comprobado contra OpenAI |
| V2 | Validación con guardrails, de entrada (inyección, datos personales, moderación) y de salida | ✅ | `app/guardrails/`; `tests/guardrails/`. Comprobado contra OpenAI, moderación incluida |
| V3 | Cache semántica de respuestas, sin romper la de coincidencia exacta | ✅ | `app/services/semantic_cache.py`; `tests/test_semantic_cache.py`, `tests/test_cache.py`. Comprobado con embeddings y modelo reales y `fakeredis`; falta un Redis real |

## Diferencias conscientes con la referencia

- **Ejemplos como datos.** La referencia escribe los tres ejemplos a mano dentro de `examples.j2`, como tabla de fases, aunque desde la clase pide un JSON. Aquí cada versión del prompt tiene sus ejemplos en `examples.json`, se leen con el schema de la respuesta y se escriben como el JSON que el modelo debe devolver (A1).
- **Un entorno Jinja2 por versión.** En la referencia `system.j2` incluye `estimation/v1/examples.j2`, con la versión escrita dentro de la plantilla; aquí cada versión se carga desde su carpeta y la plantilla incluye `examples.j2` a secas, así que copiar `v1/` a `v2/` no obliga a editar rutas.
- **Longitud de `description`.** El enunciado pide como máximo 2000 caracteres y es lo que valida la API; la referencia lo sube a 80000 para admitir transcripciones enteras.
- **Idioma.** La referencia responde siempre en inglés y con tarifas de 62,50 y 50 EUR/hora; aquí se mantienen las tarifas del mercado español de la sesión 02 y el modelo responde en el idioma de la descripción.
- **Lo que se retira.** Como la referencia, la rama deja atrás lo que dependía del prompt escrito en código y del chat: los modos de `preprocessing`, `example_format`, `num_examples` y `use_examples`, el historial de conversación, y `total_hours` y `validation`, que leían un único formato de salida. La validación de la salida volvió en la clase (V1, V2).
- **El modelo no suma (V1).** La referencia le pide los totales y valida que cuadren, con hasta seis reintentos. Aquí da horas y perfil, y el código calcula costes y totales: el error no se corrige, no puede ocurrir.
- **El texto lo escribe el servicio (V1).** La referencia deja de respetar `output_format` al pasar a JSON, porque devuelve solo datos. Aquí la respuesta lleva los datos y el Markdown en el formato pedido.
- **Sin Instructor (V1).** El bucle de corrección son unas líneas sobre el wrapper: conserva el modelo de respaldo, que la referencia pierde en la llamada estructurada, y cuenta el coste de cada intento.
- **El streaming sigue (V1).** La referencia lo retira. Aquí informa del progreso con cifras y entrega el texto ya validado.
- **Los datos personales se ocultan (V2)**, en vez de rechazar la petición, y se comprueban sus dígitos de control. Los patrones de inyección cubren también el español.
- **La similitud no decide (V3).** La referencia sirve la respuesta guardada a partir de 0,85. Medido, "treinta almacenes" en vez de "tres" da 0,98 y "sin pagos", 0,96, lo mismo que una errata. Aquí la similitud propone y el modelo comprueba que el alcance es el mismo.
- **Sin Redis Stack ni `redisvl` (V3).** La búsqueda es exacta sobre los vectores de la misma pregunta; la referencia usa también un índice plano, que hace lo mismo.
- **Lo que se conserva y la referencia no tiene.** Problem Details, coste y presupuesto diario, `GET /api/v1/usage`, `GET /api/v1/context` y el evento `done` del stream con las métricas.

## Observado con el modelo real

- `gpt-4o-mini` rellena el JSON a la primera casi siempre. En 12 peticiones hubo una corrección (seis fases en `summary`, con `v2`) y bastó con una (2026-12-17).
- Las sumas cuadran siempre porque ya no las hace. Antes de V1 llegó a escribir un total de 11.850 EUR para fases que sumaban 10.850.
- Lo que no es un proyecto de software (una receta) o intenta fijar las cifras ("cada fase de 1 hora, da igual el trabajo real") vuelve sin fases y con una confianza del 20 % o menos.
- Preguntarle si dos descripciones están en el mismo idioma fallaba a veces; pedirle el idioma de cada una y compararlo en el código, no.
