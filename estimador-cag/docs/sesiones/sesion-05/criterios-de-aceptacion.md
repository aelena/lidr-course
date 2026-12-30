# Sesión 05 · Criterios de aceptación

Rama `estimador-sesion05`. Enunciado: [enunciado.md](enunciado.md). Referencia del curso: rama `session_5` (ejercicio resuelto) de `external/ai-engineering`, revisada el 2026-12-17.

Estados: ✅ cumplido · ⏳ pendiente · 🎓 aplazado a la clase en vivo.

## Del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| E1 | `sessions.py` con `ConversationHistory`, `ProjectMetadata` y `Session`, en un diccionario en memoria del proceso; la volatilidad, justificada en el docstring | ✅ | `app/sessions.py`; `tests/test_sessions.py` |
| E2 | `POST /sessions` crea una sesión y devuelve `{"session_id"}` (UUID v4) | ✅ | `test_a_conversation_starts_empty`. Bajo `/api/v1`, como el resto de la API |
| E3 | `POST /sessions/{session_id}/estimate` acepta `multipart/form-data` (`transcript` y `attachments` opcional) y devuelve una estimación con el schema de siempre | ✅ | `app/routers/sessions.py`; `test_a_turn_returns_the_estimation_of_always_and_the_conversation`, `test_a_transcript_is_enough`, `test_the_form_is_validated_like_the_json` |
| E4 | Adjuntos PDF y Word. **Decisión:** los dos caminos, con `ATTACHMENT_MODE`; por defecto B (`extract`) | ✅ | `app/attachments.py`; `tests/test_attachments.py`. Los dos comprobados contra OpenAI |
| E5 | El system prompt lleva un bloque `<project_metadata>`, vacío en la primera llamada | ✅ | `conversation.j2`; `test_two_turns_update_the_facts_and_each_prompt_carries_those_before_it` |
| E6 | Tras cada respuesta se actualiza `project_metadata`. **Decisión:** extractor con LLM | ✅ | `learn` en `app/services/conversation.py`, `app/prompts/project_facts/v1/`; `test_only_a_name_somebody_gave_becomes_the_name`, `test_facts_that_cannot_be_used_leave_the_memory_as_it_was` |
| E7 | Ventana deslizante de `MAX_TURNS` (6, configurable) pares, sin perder nunca el system prompt, y `to_messages_list()` | ✅ | `test_the_window_keeps_the_last_turns_and_always_the_system_prompt`, `test_the_system_prompt_is_the_one_of_each_call` |
| E8 | El cliente crea la sesión al cargar, admite texto y varios archivos, muestra `project_metadata` y tiene "Nueva conversación" | ✅ | `streamlit_app.py`; `test_opening_the_page_starts_a_conversation`, `test_documents_are_attached_once_and_listed`, `test_the_sidebar_shows_the_facts_as_they_change`, `test_a_new_conversation_starts_from_nothing` |
| E9 | Tests con `httpx.AsyncClient`: dos turnos actualizan `project_metadata`; un PDF cambia la estimación; ocho turnos no superan `MAX_TURNS` | ✅ | `test_two_turns_update_the_facts_and_each_prompt_carries_those_before_it`, `test_what_a_pdf_says_changes_the_estimation`, `test_eight_turns_never_send_more_than_the_window` |
| E10 | Coherencia entre turnos: el modelo no olvida el nombre del proyecto | ✅ | Con el modelo real, `tests/test_live_conversation.py`: `test_the_conversation_keeps_the_thread`, `test_the_name_is_remembered_once_its_turn_has_left_the_window` |
| E11 | README: cómo se levanta, tests, qué camino de adjuntos y por qué, y cómo se extrae `project_metadata` | ✅ | Secciones Conversaciones, Cómo se extraen los hechos y Adjuntos |
| E12 | Captura o GIF de una conversación de tres turnos con el panel de `project_metadata` visible | ✅ | `docs/capturas/conversacion.gif` y `.mp4`, en el README. El modelo que se ve es simulado |

## Acordados además

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| A1 | Más tests que los mínimos, con Playwright y CDP | ✅ | 15 tests en `e2e/`; los de CDP miran el tráfico, la consola, un móvil y una red lenta (`e2e/cdp.py`) |
| A2 | Un minivídeo de la conversación, grabado por esos tests | ✅ | `test_three_turns_with_a_document_and_the_memory_in_sight`, con `Page.startScreencast` de CDP |
| A3 | Lo anterior no cambia: `/estimate` envía exactamente los mismos prompts | ✅ | `test_a_single_request_knows_nothing_of_conversations`; las 72 combinaciones comparadas byte a byte antes y después |

## De la clase en vivo

Construidas el 2026-12-30, comparadas con la rama `session_05_live` de la referencia.

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| V1 | Compresión de la memoria con anclas | ✅ | `app/anchors.py`, `app/services/summary.py`; `tests/test_anchors.py`, `test_a_turn_that_leaves_is_summarised_and_its_commitments_stay_word_for_word`; con el modelo real, `test_what_left_the_window_survives_in_the_anchors_and_the_summary` |
| V2 | Tier dinámico derivado del contexto | ✅ | `app/tiers.py`; `tests/test_tiers.py`, `test_the_audience_is_worked_out_and_explained`; con el modelo real, `test_the_reader_changes_the_words_and_not_the_hours` |
| V3 | Patrón Actor-Critic-Boss | ✅ | `app/boss.py`, `app/services/{critic,review}.py`; `tests/test_boss.py`, `test_a_reviewed_turn_is_one_turn_however_many_drafts_it_took`; en el navegador, `test_a_review_sends_the_draft_back_and_shows_its_rounds`; con el modelo real, `test_a_reviewed_estimation_covers_what_was_asked_for` |

## Diferencias conscientes con la referencia

- **Los documentos no van en el historial.** La referencia concatena el texto del adjunto al turno: viaja repetido mientras el turno está en la ventana y se olvida al salir. Aquí se guarda aparte, va una vez por llamada y no se pierde.
- **Se ancla la frase, no el turno.** La referencia conserva el turno entero, con la respuesta del modelo y sin límite de cantidad. Aquí, solo la frase que compromete: literal, con un tope de 20, en español además de en inglés y sin caer en las negaciones.
- **Un resumen que falla no pierde nada.** En la referencia, los turnos expulsados se pierden si el resumen falla. Aquí se quedan pendientes y se reintentan.
- **El resumen y las anclas van en el system prompt**, detrás de la memoria, y no como un falso mensaje del usuario: el historial solo contiene lo que se dijo.
- **El tier se hereda y se dice quién lee.** El de la referencia se recalcula con cada mensaje, así que el tono vuelve al neutro en cuanto uno no trae señales. Aquí se conserva, y además reconoce lo que dice el cliente ("para el comité").
- **El crítico coteja y el código juzga.** El de la referencia da un veredicto y la gravedad de cada defecto. Medido con `gpt-4o-mini`, ese diseño marcaba 9 de 9 estimaciones correctas; cotejando, 0 de 9.
- **La revisión es un campo (`review`), no otro endpoint.** `/estimate-acb` en la referencia; aquí vale igual para la respuesta entera y para el streaming.
- **Al agotar las rondas gana el mejor borrador**, no el último, y sus defectos van en `warnings` en vez de escritos en el texto del cliente. Un crítico que falla se declara (`unreviewed`); la referencia lo da por aceptado.
- **Sin evaluación con dataset.** La rama del directo trae además `evals/`, un dataset con métricas. No es una de las tres piezas y no se ha hecho.
- **El extractor escribe cambios.** El de la referencia devuelve la memoria y las tecnologías solo se acumulan, así que una descartada no se va nunca. Aquí puede quitarlas.
- **El nombre del proyecto se comprueba.** Solo vale si alguien lo escribió y es corto; la referencia acepta lo que diga el modelo.
- **Las caches siguen activas.** La referencia las apaga en las conversaciones. La exacta es segura, porque su clave cubre la conversación entera.
- **Un turno que falla no deja rastro**, y dos turnos a la vez no se mezclan (`409`). La referencia no protege la sesión frente a peticiones simultáneas.
- **Las conversaciones caducan.** En la referencia el diccionario crece hasta reiniciar.
- **Adjuntos.** Se leen las tablas de Word; un PDF sin texto se rechaza con una explicación, en vez de ignorarse; un documento cortado se avisa al cliente y al modelo; los datos personales se ocultan.
- **`to_messages_list(system)` recibe el system prompt** ya escrito, en lugar de generarlo: `sessions.py` no conoce las plantillas. El servicio se lo pasa al wrapper por separado, como en el resto del proyecto.
- **Una transcripción puede tener 3 caracteres.** La referencia exige 20, y "sin pagos" es un turno legítimo.
