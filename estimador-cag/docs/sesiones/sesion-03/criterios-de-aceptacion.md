# Sesión 03 · Criterios de aceptación

Rama `estimador-sesion03`. Enunciado: [enunciado.md](enunciado.md). Referencia del curso: rama `session_3` de `external/ai-engineering`, revisada el 2026-11-29.

Estados: ✅ cumplido · ⏳ pendiente · 🎓 aplazado a la clase en vivo.

## Del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| E1 | `streamlit run streamlit_app.py` abre una interfaz de chat en el navegador | ✅ | Comprobado en el navegador; `test_it_starts_with_an_empty_chat` |
| E2 | Se puede pegar una transcripción y se recibe una estimación | ✅ | `test_a_transcription_gets_an_estimation` |
| E3 | La conversación persiste en pantalla y admite varias preguntas seguidas (`st.session_state`) | ✅ | `test_the_conversation_stays_on_screen_and_travels_with_each_question` |
| E4 | La respuesta se muestra en streaming, no de golpe | ✅ | Comprobado en el navegador contra OpenAI; `st.write_stream` |
| E5 | La API key se lee de la configuración, nunca del código | ✅ | Solo la lee la API, de `.env` o del entorno; la interfaz no tiene clave. Sin claves en el historial de git |
| E6 | El system prompt es el mismo que el del endpoint CAG | ✅ | El chat usa la API; `test_it_sends_the_same_system_prompt_as_the_endpoint` |
| E7 | Panel lateral de solo lectura con el system prompt | ✅ | `test_the_sidebar_shows_the_system_prompt_the_service_sends`, `test_the_sidebar_has_nothing_to_edit` |
| E8 | Panel lateral con las estimaciones de ejemplo inyectadas | ✅ | `test_the_sidebar_shows_the_system_prompt_the_service_sends` |
| E9 | Panel lateral con las métricas de la última llamada: modelo, tokens de entrada, tokens de salida y tiempo | ✅ | `test_the_sidebar_shows_the_metrics_of_the_last_call` |

## Acordados además

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| A1 | La API ofrece la estimación en streaming por Server-Sent Events (`POST /api/v1/estimate/stream`) | ✅ | `tests/test_estimate_stream.py`; probado por HTTP contra OpenAI |
| A2 | Los errores de la API siguen Problem Details (RFC 9457, `application/problem+json`) | ✅ | `tests/test_problems.py` |
| A3 | La interfaz de chat pasa por la API en cada llamada; no llama al LLM ni importa el servicio | ✅ | `test_the_interface_imports_nothing_from_the_service`; comprobado en el navegador con los dos procesos |
| A4 | Los ejemplos de contexto llevan costes a tarifas del mercado español y el validador los comprueba | ✅ | `test_raw_examples_are_priced_at_the_rates_the_prompt_gives` |
| A5 | Coste por llamada (`cost_usd`) con los tokens reales, gasto acumulado del día (UTC) en `GET /api/v1/usage` y dos umbrales globales en la configuración: presupuesto diario, que bloquea con un problema `429` o solo avisa según `BUDGET_ACTION`, y aviso por respuesta cara. El panel lateral muestra el coste de la última llamada y el gasto del día | ✅ | `tests/test_costs.py`, `tests/test_budget.py`, `tests/test_budget_api.py`; entre ellos `test_the_call_that_crosses_the_budget_is_answered_and_the_next_one_is_rejected`, `test_a_spent_budget_is_a_429_problem_that_says_when_to_retry`, `test_a_spent_budget_becomes_an_error_event_in_the_stream`, `test_with_the_warn_action_a_spent_budget_still_answers` y `test_a_response_above_the_alert_logs_a_warning_and_still_counts`. En la interfaz, `test_the_spend_is_updated_when_a_stream_ends` y `test_a_spent_budget_is_shown_in_the_chat_and_in_the_sidebar`. Sin comprobar todavía contra un proveedor real ni en el navegador |

## De la clase en vivo

Estaban en la rama de referencia y se aplazaron a la clase del 2026-12-01. Construidos el 2026-12-12:

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| V1 | Capa sobre el LLM con LiteLLM: reintentos, timeout y cambio a un modelo de respaldo. El streaming sigue informando de tokens y `finish_reason` reales en el evento `done` | ✅ | `app/services/llm_wrapper.py`; `tests/test_llm_wrapper.py`. Comprobado contra OpenAI: llamada completa, streaming y respaldo forzado. El respaldo hacia Anthropic no se ha visto completar una respuesta (cuenta sin saldo) |
| V2 | Cache de respuestas en Redis, con `cache_hit` en la respuesta. La clave cubre todo lo que se envía al modelo: system prompt, conversación completa, modelo y parámetros de generación | ✅ | `app/services/cache.py`; `tests/test_cache.py`, entre ellos `test_the_second_identical_request_does_not_call_the_model`, `test_anything_sent_to_the_model_changes_the_key`, `test_a_truncated_answer_is_not_cached` y `test_a_redis_that_is_down_is_a_miss_not_an_error`. En la interfaz, `test_an_answer_from_the_cache_is_marked_in_the_sidebar`. Comprobado contra `fakeredis` y contra un Redis real (`TEST_REDIS_URL`) |
| V3 | Coste por llamada (`cost_usd`), adelantado en A5, y el gasto del día en Redis: compartido entre procesos y conservado tras un reinicio | ✅ | `RedisSpendStore` en `app/services/budget.py`; `test_two_processes_share_the_spend_and_a_restart_keeps_it`, `test_with_redis_down_the_spend_is_counted_in_memory`, `test_a_cached_answer_has_no_tokens_and_costs_nothing`. Comprobado también contra un Redis real, reiniciando la API y Redis |

## Diferencias conscientes con la referencia

- **Formato SSE.** La referencia envía el texto en crudo, partido en varias líneas `data:`; aquí cada fragmento va como cadena JSON. El evento `done` lleva además las métricas.
- **Historial.** La referencia envía al modelo solo el último mensaje; aquí viaja la conversación completa (`history`).
- **Panel lateral.** El de la referencia muestra la URL del endpoint, los modelos y el TTL de la cache; el enunciado pide prompt, contexto y métricas, que es lo que muestra el nuestro.
- **Contexto por HTTP.** Para que la interfaz no importe el servicio, la API expone `GET /api/v1/context`; la referencia no lo necesita porque su panel no muestra el prompt.
- **Errores.** La referencia devuelve `500` con `{"detail": ...}`; aquí son Problem Details y un fallo del proveedor es `502`.
- **Sin acotar todavía.** La referencia limita la entrada (transcripción de al menos 50 caracteres, topes en `max_tokens` y `num_examples`) e incluye `Dockerfile` y CORS desde la sesión 2. Aquí no están.

## Decisiones de la clase en vivo

- **Clave de cache con el historial (2026-12-01).** La referencia calcula la clave con el system prompt y un único mensaje, porque su chat no envía historial. El nuestro sí: si la clave lo dejara fuera, la misma pregunta de seguimiento en dos conversaciones distintas ("¿y sin el panel de administración?") devolvería la respuesta de la otra. Al pegar una transcripción el historial está vacío, así que en ese caso la clave equivale a system prompt + mensaje y acierta las mismas veces.
- **Funciones en lugar de una clase (2026-12-12).** La referencia envuelve LiteLLM en una clase `LLMWrapper`; aquí son funciones de módulo (`complete`, `stream`) sobre un `Completion` inmutable, y la cache es otro módulo que el wrapper consulta.
- **Solo se guardan respuestas completas.** Una respuesta cortada por `max_tokens` no entra en la cache, para que repetir la petición vuelva a preguntar al modelo.
- **Redis nunca rompe una petición.** Sin Redis o con Redis caído no hay cache y el gasto se cuenta en memoria; la API avisa en el log y sigue respondiendo.
