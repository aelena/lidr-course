# Estimador CAG

<!-- badges-start -->
[![Tests](https://img.shields.io/github/actions/workflow/status/aelena/lidr-course/tests.yml?style=flat&logo=github&label=tests)](https://github.com/aelena/lidr-course/actions/workflows/tests.yml) [![Version](https://img.shields.io/badge/version-0.1.0-blue?style=flat)](https://github.com/aelena/lidr-course/blob/estimador-cag/estimador-cag/pyproject.toml) [![Python](https://img.shields.io/badge/python-3.14+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/) [![FastAPI](https://img.shields.io/badge/fastapi-0.165+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/) [![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)
<!-- badges-end -->

Servicio que genera estimaciones de proyectos de software a partir de la transcripción de una reunión con el cliente. Es una API HTTP con una interfaz de chat en el navegador que la consume.

Usa **CAG (Cache-Augmented Generation)**: las estimaciones anteriores de la empresa viajan en el prompt de cada llamada al LLM, y el modelo las toma como referencia para calibrar tareas, horas, equipo y duración. No hay base de datos vectorial ni paso de recuperación.

## Características

- Interfaz de chat en Streamlit, cliente HTTP de la API: se pega la transcripción, la estimación aparece en streaming según la escribe el modelo y se puede seguir preguntando sobre ella.
- Panel lateral de solo lectura con el system prompt, las estimaciones de ejemplo inyectadas, las métricas y el coste de la última llamada, y el gasto del día.
- Endpoint `POST /api/v1/estimate` que recibe una transcripción y devuelve la estimación en markdown.
- Una sola capa de acceso a los modelos, sobre [LiteLLM](https://docs.litellm.ai/): cambiar de proveedor es cambiar la configuración, con reintentos, tiempo máximo y un modelo de respaldo que responde cuando el principal falla.
- Cache de respuestas en Redis: una pregunta idéntica a otra ya contestada se responde al instante, sin llamar al modelo y sin coste.
- Tres formas de tratar una transcripción con ruido: enviarla tal cual, dar instrucciones de limpieza en el prompt, o extraer antes los requisitos con una primera llamada.
- Validación opcional de cada estimación: estructura, sumas de horas y costes, y respuestas cortadas.
- Endpoint `POST /api/v1/estimate/stream`, que envía la estimación por Server-Sent Events según la escribe el modelo.
- Ejemplos de contexto en JSON (`app/context/examples.json`), fáciles de ampliar sin tocar código.
- Coste en USD de cada llamada, calculado con los tokens que informa el proveedor, y gasto acumulado del día en `GET /api/v1/usage`, compartido en Redis entre procesos y reinicios.
- Presupuesto diario global, que al agotarse bloquea las llamadas o solo avisa, según la configuración, y aviso en el log cuando una respuesta sale cara.
- Errores en formato Problem Details (RFC 9457), iguales en todos los endpoints.
- Configuración validada al arrancar con `pydantic-settings`.
- Documentación interactiva (Swagger) en `/docs`.

## Arquitectura CAG

El "cache" de CAG es el mensaje de sistema: instrucciones y ejemplos definidos en código, que se ensamblan igual en cada llamada. No es la [cache de respuestas](#cache-de-respuestas) en Redis, que guarda lo que el modelo contestó.

```mermaid
flowchart TB
    subgraph FASE1["FASE 1 · Construcción del cache — estático, definido en código"]
        direction TB
        I["<b>① Instrucciones del sistema</b><br/><i>app/services/llm_service.py</i><br/>· Contrato de salida<br/>· Tarifas del mercado español (40–60 €/h)<br/>· Persona y tono<br/>build_system_prompt()"]
        E["<b>② Ejemplos canónicos</b><br/><i>app/context/examples.py</i><br/>· 5 estimaciones modelo<br/>· Few-shot in-context learning<br/>· Inyectados literalmente<br/>RAW_EXAMPLES"]
        A["<b>③ Prompt assembler</b><br/>build_system_prompt<br/>format_examples_for_prompt"]
        C["<b>④ Mensaje de sistema ensamblado · EL CACHE</b><br/>instrucciones + hasta 5 ejemplos (3 por defecto)<br/><i>Idéntico llamada tras llamada: es el prefijo<br/>que los proveedores pueden cachear</i>"]
        I --> A
        E --> A
        A --> C
    end
    subgraph FASE2["FASE 2 · Inferencia — dinámico, una vez por petición"]
        direction LR
        U["<b>⑤ Petición del usuario</b><br/><i>app/schemas/estimation.py</i><br/>transcription<br/>preprocessing<br/>EstimationRequest<br/><i>solo esto cambia entre llamadas</i>"]
        M["<b>⑥ llm_wrapper.complete() · stream()</b><br/><i>app/services/llm_wrapper.py</i><br/>messages = [<br/>role: system → content: ⟨ cache ⟩<br/>role: user → content: ⟨ transcription ⟩<br/>]"]
        L["<b>⑦ Llamada al modelo</b><br/><i>LiteLLM → proveedor</i><br/>LLM_MODEL y, si falla,<br/>LLM_FALLBACK_MODEL<br/><i>solo si la pregunta<br/>no está en Redis</i>"]
        R["<b>⑧ Respuesta estructurada</b><br/>EstimationResponse"]
        U --> M
        M --> L
        L --> R
    end
    C -. "reutilizado en cada llamada" .-> M

    classDef instrucciones stroke:#6366f1,stroke-width:3px
    classDef ejemplos stroke:#10b981,stroke-width:3px
    classDef assembler stroke:#a855f7,stroke-width:3px
    classDef cache stroke:#22d3ee,stroke-width:3px
    classDef peticion stroke:#f59e0b,stroke-width:3px
    classDef respuesta stroke:#f43f5e,stroke-width:3px
    class I instrucciones
    class E ejemplos
    class A assembler
    class C,M cache
    class U peticion
    class L,R respuesta
```

El mensaje de sistema solo cambia si la petición cambia las opciones que lo construyen (`use_examples`, `num_examples`, `example_format`, `preprocessing`).

Que el proveedor cobre menos por él depende de su tamaño. Medido con `gpt-4o-mini` en llamadas repetidas:

| `num_examples` | Tokens de entrada de la llamada | Tokens servidos desde cache |
|---|---|---|
| `0` | 177 | 0 |
| `3` (por defecto) | 1137 | 1024 |
| `5` | 1845 | 1792 |

OpenAI cachea la entrada a partir de 1024 tokens. Sin ejemplos el mensaje no llega; con los tres por defecto ya lo supera, y a partir de la segunda llamada casi todo el prefijo se sirve desde cache. Con Anthropic habría que marcar además el bloque con `cache_control`, cosa que el servicio no hace.

### Cómo viaja una petición

Ciclo de vida de `POST /api/v1/estimate`:

```mermaid
flowchart TB
    CLIENT["<b>CLIENT</b><br/>curl -X POST /api/v1/estimate<br/>{ transcription: …, preprocessing: none }"]

    subgraph API["API LAYER"]
        direction LR
        ROUTER["<i>app/routers/estimations.py</i><br/><b>create_estimation(request)</b><br/><i>orquesta: llamada al servicio · validación · build de la respuesta</i>"]
        SCHEMAS["<i>app/schemas/estimation.py</i><br/>EstimationRequest<br/>EstimationResponse<br/>EstimationValidation"]
    end

    subgraph SERVICE["SERVICE LAYER"]
        direction LR
        LLM["<i>app/services/llm_service.py</i><br/><b>generate_estimation() · build_system_prompt()</b><br/><i>build del prompt · preprocesado · coste y métricas de la petición</i>"]
        WRAPPER["<i>app/services/llm_wrapper.py</i><br/><b>complete() · stream()</b><br/><i>única puerta a los modelos: cache · reintentos · timeout · modelo de respaldo · log llm_call</i>"]
        BUDGET["<i>app/services/budget.py</i><br/><b>check_budget() · record_spend()</b><br/><i>gasto del día y presupuesto diario</i>"]
    end

    subgraph CONTEXT["CONTEXT"]
        EXAMPLES["<i>app/context/examples.py</i><br/>RAW_EXAMPLES (× 5)<br/>select_examples()<br/>format_examples_for_prompt()<br/><i>→ inyectados en el system prompt (CAG)</i>"]
    end

    subgraph VALIDATION["VALIDATION"]
        EVAL["<i>app/services/evaluation.py</i><br/><b>evaluate_estimation_structure(estimation, finish_reason)</b><br/><i>→ { is_valid, task_count, checks, issues }</i><br/>6 checks deterministas, 8 si hay costes · no llama al LLM"]
    end

    EXTERNAL["<b>EXTERNAL · LiteLLM → OpenAI / Anthropic / …</b><br/>LLM_MODEL<br/>LLM_FALLBACK_MODEL si el principal falla<br/><i>coste · latencia</i>"]
    REDIS[("<b>REDIS</b> · opcional<br/><i>app/services/cache.py · redis_client.py</i><br/>estimation:⟨hash⟩ → respuesta<br/>spend:⟨día⟩ → gasto")]

    CLIENT --> ROUTER
    ROUTER -. valida con .- SCHEMAS
    ROUTER --> LLM
    EXAMPLES --> LLM
    LLM --> WRAPPER
    LLM --> BUDGET
    WRAPPER -- "① ¿ya contestada?" --> REDIS
    WRAPPER -- "② si no" --> EXTERNAL
    BUDGET --> REDIS
    ROUTER -- "si evaluate" --> EVAL

    classDef api stroke:#3b82f6,stroke-width:3px
    classDef service stroke:#a855f7,stroke-width:3px
    classDef context stroke:#10b981,stroke-width:3px
    classDef validation stroke:#f59e0b,stroke-width:3px
    classDef external stroke:#ef4444,stroke-width:3px
    classDef store stroke:#22d3ee,stroke-width:3px
    class ROUTER,SCHEMAS api
    class LLM,WRAPPER,BUDGET service
    class REDIS store
    class EXAMPLES context
    class EVAL validation
    class EXTERNAL external
```

## Requisitos

- Python 3.14 o superior
- [uv](https://docs.astral.sh/uv/)
- Una API key de OpenAI o de Anthropic
- Opcional: Redis, para la cache de respuestas y para que el gasto del día sobreviva a un reinicio. El `docker-compose.yml` del proyecto arranca uno con Docker

## Instalación

```bash
git clone https://github.com/aelena/lidr-course.git
cd lidr-course/estimador-cag
uv sync
```

## Configuración

Copia la plantilla y rellena la clave del proveedor que vayas a usar:

```bash
cp .env.example .env
```

| Variable | Descripción | Valor por defecto |
|---|---|---|
| `OPENAI_API_KEY` | API key de OpenAI | Sin valor; obligatoria si `LLM_PROVIDER=openai` |
| `ANTHROPIC_API_KEY` | API key de Anthropic | Sin valor; obligatoria si `LLM_PROVIDER=anthropic` |
| `LLM_PROVIDER` | Proveedor a utilizar: `openai` o `anthropic` | `openai` |
| `LLM_MODEL` | Modelo a utilizar | `gpt-4o-mini` |
| `LLM_FALLBACK_MODEL` | Modelo de respaldo, que responde cuando `LLM_MODEL` falla. Con el nombre que le da LiteLLM: `gpt-4o`, `anthropic/claude-haiku-4-5`. Ver [Proveedores, reintentos y modelo de respaldo](#proveedores-reintentos-y-modelo-de-respaldo) | Sin valor: no hay respaldo |
| `LLM_TIMEOUT_SECONDS` | Segundos que se espera a un modelo antes de dar la llamada por fallida | `30` |
| `LLM_RETRIES` | Reintentos de una llamada fallida antes de pasar al modelo de respaldo | `2` |
| `REDIS_URL` | Dirección de Redis (`redis://127.0.0.1:6379/0`), donde viven la cache de respuestas y el gasto del día. Ver [Cache de respuestas](#cache-de-respuestas) | Sin valor: no hay cache y el gasto se cuenta en memoria |
| `CACHE_TTL_SECONDS` | Segundos que una respuesta guardada se sirve desde la cache antes de volver a preguntar al modelo | `86400` (un día) |
| `APP_ENV` | Entorno de ejecución | `development` |
| `LOG_LEVEL` | Nivel de logging (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) | `DEBUG` |
| `DAILY_BUDGET_USD` | Presupuesto diario en USD para todo el servicio. Ver [Coste y presupuesto diario](#coste-y-presupuesto-diario) | Sin valor: no hay presupuesto |
| `BUDGET_ACTION` | Qué hace la API cuando el gasto del día alcanza el presupuesto: `block` (rechaza las llamadas) o `warn` (avisa en el log y sigue) | `block` |
| `COST_ALERT_USD` | Coste en USD a partir del cual una sola respuesta deja un aviso en el log | Sin valor: no hay aviso |
| `ESTIMATOR_API_BASE_URL` | Dirección de la API. Solo la usa la interfaz de chat | `http://127.0.0.1:8000` |

La aplicación no arranca si falta la clave del proveedor seleccionado, ni si un umbral de gasto tiene un valor que no es válido. Si cambias a Anthropic, cambia también `LLM_MODEL` (por ejemplo, `claude-haiku-4-5`). El modelo de respaldo necesita la clave de su propio proveedor: si falta, la API arranca igual, avisa en el log (`fallback_without_api_key`) y funciona sin respaldo.

`.env` está en `.gitignore`: las claves no se versionan.

### Dónde vive la clave

La API key solo la lee la API, de `.env` o del entorno. La interfaz de chat no tiene clave ni la necesita: lo único que configura es la dirección de la API (`ESTIMATOR_API_BASE_URL`). Así la clave no llega nunca al proceso que atiende al navegador.

## Uso

El estimador son dos procesos: la API, que construye el prompt y llama al LLM, y la interfaz de chat, que es un cliente de la API.

```mermaid
flowchart LR
    B["Navegador"] --> S["<b>Interfaz de chat</b><br/>streamlit_app.py · ui/api_client.py<br/><i>sin API key, no llama al LLM</i>"]
    S -- "HTTP · SSE<br/>POST /api/v1/estimate/stream<br/>GET /api/v1/context<br/>GET /api/v1/usage" --> A["<b>API</b><br/>FastAPI · app/<br/><i>prompt CAG, API key, validación</i>"]
    C["curl · Swagger · otros clientes"] --> A
    A -- "LiteLLM" --> L["OpenAI / Anthropic / …"]
    A -. "opcional" .-> R[("Redis<br/><i>cache de respuestas<br/>gasto del día</i>")]
```

Todo lo que llega al modelo pasa por la API. Así, lo que la API añada (reintentos, cambio de proveedor, cache, control de coste) vale para cualquier cliente, incluido el chat.

Arranca primero la API y después, en otra terminal, la interfaz:

```bash
uv run uvicorn app.main:app --reload
uv run streamlit run streamlit_app.py
```

La API queda en `http://127.0.0.1:8000` (documentación en `/docs`) y el chat en `http://localhost:8501`.

Para tener cache de respuestas, arranca antes Redis y dile a la API dónde está, con `REDIS_URL=redis://127.0.0.1:6379/0` en `.env`:

```bash
docker compose up -d
```

### Interfaz de chat

Pega la transcripción de la reunión en el cuadro de texto inferior y pulsa Enter (Mayús+Enter añade un salto de línea).

La conversación se guarda en `st.session_state`, así que permanece en pantalla mientras dure la sesión del navegador, y cada pregunta viaja a la API junto con los turnos anteriores (`history`): después de una estimación puedes pedir cambios ("¿y sin la app móvil?") sin volver a pegar la transcripción. Recargar la página empieza una conversación nueva.

La respuesta se muestra en streaming: la interfaz lee los eventos de `POST /api/v1/estimate/stream` y `st.write_stream` pinta cada fragmento en cuanto llega. Con `gpt-4o-mini` el primer fragmento tarda uno o dos segundos y una estimación entera entre seis y diez.

La interfaz no importa nada de `app/`: solo conoce la API por HTTP (`ui/api_client.py`). Si la API no está arrancada, la página lo dice y ofrece reintentar. Si la API devuelve un problema (una petición inválida, un fallo del proveedor, el presupuesto diario agotado), se muestra su título y su detalle en el chat y ese turno no se guarda.

La dirección de la API se lee de `ESTIMATOR_API_BASE_URL`: variable de entorno o `.env`, después los [secretos de Streamlit](https://docs.streamlit.io/develop/concepts/connections/secrets-management), y por defecto `http://127.0.0.1:8000`.

#### Panel lateral

La barra lateral (se pliega con la flecha de su esquina) muestra, sin permitir editar nada:

| Sección | Contenido |
|---|---|
| Última llamada | Modelo y proveedor, un aviso si la respuesta salió de la cache, tokens de entrada, tokens de salida, tiempo de respuesta total, tiempo hasta el primer token y coste en USD. Llegan en el evento `done` del stream y se actualizan al terminar cada respuesta |
| Gasto de hoy | Lo que la API lleva gastado en el día UTC y, si hay presupuesto diario, el presupuesto y una barra con la parte consumida. Lo informa `GET /api/v1/usage` y se actualiza al terminar cada respuesta |
| System prompt | El mensaje de sistema completo que la API envía en cada llamada. Lo informa `GET /api/v1/context` |
| Contexto estático inyectado | Las estimaciones anteriores que viajan dentro del system prompt (3 por defecto), cada una con el resumen de su reunión, sus horas y su coste |

Los tokens de entrada crecen con cada turno, porque la conversación entera vuelve a enviarse; el system prompt, en cambio, es idéntico en todas las llamadas. "Nueva conversación" vacía el chat y las métricas.

El gasto de hoy no es el de la conversación ni el de la sesión del navegador: es el de la API entera, con las llamadas de cualquier cliente, así que "Nueva conversación" no lo pone a cero. Cuando el presupuesto está agotado, el panel lo avisa y dice si la API está rechazando las llamadas o solo dejando el aviso en su log.

### Generar una estimación con la API

```bash
curl -X POST http://127.0.0.1:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{"transcription": "El cliente necesita una landing page con formulario de contacto y un blog. El plazo ideal es de 4 semanas."}'
```

Respuesta:

```json
{
  "estimation": "## Estimación: Landing Page y Blog ...",
  "model": "gpt-4o-mini",
  "provider": "openai",
  "finish_reason": "stop",
  "total_hours": 130.0,
  "input_tokens": 1013,
  "output_tokens": 122,
  "latency_ms": 3850,
  "cost_usd": 0.00022515,
  "cache_hit": false,
  "extracted_requirements": null,
  "validation": null
}
```

`estimation` es el markdown tal como lo escribe el modelo. `total_hours` no sale del modelo: se suma en código a partir de las tareas del desglose, y es `null` si no se pudo leer ninguna. `cost_usd` tampoco sale del modelo: se calcula con los tokens de la respuesta y una tabla de precios (ver [Coste y presupuesto diario](#coste-y-presupuesto-diario)). `cache_hit` es `true` cuando la estimación salió de la [cache de respuestas](#cache-de-respuestas): entonces no hay tokens ni coste.

Solo `transcription` es obligatorio. El resto de campos del cuerpo ajustan cómo se construye el prompt y cómo se llama al modelo:

| Campo | Descripción | Valor por defecto |
|---|---|---|
| `preprocessing` | Tratamiento de una transcripción con ruido: `none`, `inline_cleaning` o `two_phase` | `none` |
| `use_examples` | Inyecta las estimaciones anteriores; `false` permite comparar sin contexto | `true` |
| `num_examples` | Máximo de estimaciones anteriores a inyectar | `3` |
| `example_format` | Formato de los ejemplos en el prompt: `markdown` o `json` | `markdown` |
| `model` | Modelo a usar en lugar de `LLM_MODEL`, con el nombre que le da LiteLLM (`gpt-4o`, `anthropic/claude-haiku-4-5`). Un modelo elegido aquí no tiene respaldo | `LLM_MODEL` |
| `max_tokens` | Máximo de tokens que puede generar el modelo | `4096` |
| `reasoning_effort` | Cuánto razona el modelo antes de responder: `low`, `medium` o `high`. Un modelo que no razona (por ejemplo, `gpt-4o-mini`) lo ignora | sin razonamiento |
| `evaluate` | Añade a la respuesta, en `validation`, una comprobación de la estructura de la estimación | `false` |

Modos de `preprocessing`:

- `none`: la transcripción se envía tal cual.
- `inline_cleaning`: el prompt de sistema indica al modelo cómo leer una reunión real (ignorar charla informal, resolver contradicciones, interpretar jerga).
- `two_phase`: una primera llamada al LLM convierte la transcripción en una lista de requisitos, que es lo que recibe la llamada de estimación. La lista vuelve en `extracted_requirements`, y los tokens y el coste de ambas llamadas se suman.

Con `"evaluate": true`, `validation` indica si la estimación tiene desglose de tareas, total de horas, equipo y duración, si el total que escribió el modelo coincide con la suma de las tareas (y lo mismo con los costes, cuando los hay) y si el modelo terminó sin cortarse. El modelo se equivoca al sumar con cierta frecuencia, y esta comprobación lo detecta.

### Formato de salida

`app/services/llm_service.py` tiene dos instrucciones de salida y una asignación que elige la activa:

- `PROMPT_OUTPUT_BASIC` (activa): pide una estimación sin fijar la estructura, así que el modelo imita la de los ejemplos.
- `PROMPT_OUTPUT_STRUCTURED`: fija resumen, tabla de tareas con horas y coste en EUR, totales, y riesgos y supuestos.

Para cambiarla, edita `ACTIVE_OUTPUT_PROMPT`.

### Tarifas

El prompt de sistema da tarifas de referencia en EUR por hora, sin IVA, y los ejemplos están valorados con las mismas:

| Perfil | EUR/hora |
|---|---|
| Desarrollo | 55 |
| Diseño UI/UX | 45 |
| Testing y QA | 40 |
| Análisis, ingeniería de datos, migración de datos e integraciones con terceros | 60 |

Son una estimación de lo que factura una agencia de software en España, no datos de un estudio de mercado. Para ajustarlas, cambia `RATES` en `app/services/llm_service.py` y el `rate` de las tareas en `app/context/examples.json`; un test comprueba que ambos coinciden.

En Windows, Git Bash y PowerShell pueden enviar los acentos en una codificación que la API rechaza con un 400. Guarda el cuerpo en un archivo UTF-8 y envíalo con `--data-binary "@body.json"`, o usa Swagger.

### Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/v1/estimate` | Genera una estimación a partir de una transcripción |
| `POST` | `/api/v1/estimate/stream` | Genera la estimación en streaming (Server-Sent Events) |
| `GET` | `/api/v1/context` | System prompt y estimaciones de ejemplo que envía una petición por defecto (solo lectura) |
| `GET` | `/api/v1/usage` | Gasto del día (UTC), presupuesto diario y lo que queda de él (solo lectura) |
| `GET` | `/health` | Estado del servicio, entorno, proveedor y modelo |
| `GET` | `/docs` | Documentación Swagger |
| `GET` | `/redoc` | Documentación ReDoc |

Una respuesta cortada por `max_tokens` devuelve `200` con `finish_reason` distinto de `stop`.

### Errores

Todos los errores de la API siguen [Problem Details (RFC 9457)](https://www.rfc-editor.org/rfc/rfc9457): el cuerpo es `application/problem+json` y siempre tiene la misma forma, venga el error de la validación, del proveedor de LLM o de un fallo interno.

```json
{
  "type": "urn:estimador-cag:problem:validation-error",
  "title": "The request is not valid",
  "status": 422,
  "detail": "1 field(s) failed validation.",
  "instance": "/api/v1/estimate",
  "errors": [
    { "pointer": "/transcription", "detail": "String should have at least 1 character" }
  ]
}
```

| Estado | `type` | Cuándo |
|---|---|---|
| `422` | `urn:estimador-cag:problem:validation-error` | El cuerpo no es válido. `errors` lleva una entrada por campo, con un puntero JSON al campo (`/history/0/role`) |
| `429` | `urn:estimador-cag:problem:budget-exceeded` | El gasto del día ha alcanzado `DAILY_BUDGET_USD` y `BUDGET_ACTION` es `block`. `detail` trae lo gastado y el límite, y la cabecera `Retry-After`, los segundos que faltan para las 00:00 UTC |
| `502` | `urn:estimador-cag:problem:llm-provider-error` | Fallan el modelo y, si lo hay, su respaldo, o no devuelven una estimación utilizable. `detail` nombra los modelos que se intentaron y trae el mensaje del último |
| `404`, `405`… | `about:blank` | Errores HTTP genéricos: el título es el del propio estado |
| `500` | `about:blank` | Fallo inesperado. La causa va al log, no a la respuesta |

`type` identifica la clase de problema y es estable: un cliente puede decidir por él sin interpretar textos. `instance` es la ruta de la petición que falló.

### Respuesta en streaming

`POST /api/v1/estimate` responde de una vez. `POST /api/v1/estimate/stream` acepta el mismo cuerpo y envía el texto según lo escribe el modelo, como [Server-Sent Events](https://developer.mozilla.org/docs/Web/API/Server-sent_events):

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/estimate/stream \
  -H "Content-Type: application/json" \
  -d '{"transcription": "El cliente necesita una landing page con formulario de contacto y un blog."}'
```

```text
event: token
data: "## Estim"

event: token
data: "ación: Landing Page\n\n"

event: done
data: {"model": "gpt-4o-mini", "provider": "openai", "finish_reason": "stop", "total_hours": 130.0, "input_tokens": 1118, "output_tokens": 405, "latency_ms": 4801, "extracted_requirements": null, "first_token_ms": 791, "cost_usd": 0.0004107, "cache_hit": false, "validation": null}
```

El `data` de cada evento es JSON:

| Evento | `data` |
|---|---|
| `token` | Una cadena con el siguiente fragmento del texto. Va codificada como JSON para que los saltos de línea no rompan el formato: hay que decodificarla antes de concatenar |
| `done` | Los campos de la respuesta de `/estimate` salvo `estimation`, más `first_token_ms`. Es el último evento de una respuesta correcta |
| `error` | Un objeto Problem Details (ver [Errores](#errores)) si el proveedor falla o si el presupuesto diario está agotado. Para entonces el estado HTTP ya es 200, así que el fallo se comunica con este evento |

Además de las opciones de `/estimate`, el cuerpo admite `history`: los turnos anteriores de la conversación (`{"role": "user" | "assistant", "content": "..."}`, del más antiguo al más reciente), para seguir preguntando sobre una estimación. Un cuerpo inválido devuelve `422` antes de empezar a transmitir.

En Windows, usa `127.0.0.1` en lugar de `localhost` en los clientes: `localhost` prueba antes IPv6, donde uvicorn no escucha, y cada conexión tarda unos dos segundos más.

La interfaz de chat consume este endpoint. Por debajo, el endpoint llama a `stream_estimation`, en `app/services/llm_service.py`, que también se puede usar directamente desde Python:

```python
from app.services.llm_service import stream_estimation

stream = stream_estimation([{"role": "user", "content": "El cliente necesita..."}])
for delta in stream:
    print(delta, end="", flush=True)

stream.result  # mismas claves que la respuesta del endpoint, más first_token_ms
```

Recibe la conversación completa (mensajes `user` y `assistant` alternados, el último del usuario), de modo que se puede seguir preguntando sobre una estimación. Construye el mismo mensaje de sistema que el endpoint, acepta las mismas opciones (`GenerationOptions`) y no llama al proveedor hasta que se empieza a iterar. `first_token_ms` es el tiempo hasta el primer fragmento; `latency_ms`, el total.

### Proveedores, reintentos y modelo de respaldo

Ninguna parte del servicio llama al SDK de un proveedor. Todas las llamadas pasan por `app/services/llm_wrapper.py`, que habla con [LiteLLM](https://docs.litellm.ai/): la misma petición sirve para OpenAI, Anthropic o cualquier otro proveedor que LiteLLM conozca, y la respuesta vuelve siempre con la misma forma (texto, `finish_reason`, tokens de entrada y de salida). Cambiar de proveedor es cambiar `LLM_PROVIDER` y `LLM_MODEL`; el código que construye el prompt y el que calcula el coste no se enteran.

Lo que el wrapper hace con cada llamada:

```mermaid
flowchart LR
    S["llm_service<br/><i>prompt + conversación</i>"] --> P["<b>LLM_MODEL</b><br/>hasta LLM_RETRIES reintentos<br/>LLM_TIMEOUT_SECONDS por intento"]
    P -- "responde" --> OK["Completion<br/><i>texto · finish_reason · tokens · modelo que respondió</i>"]
    P -- "sigue fallando" --> F["<b>LLM_FALLBACK_MODEL</b><br/>mismos reintentos y timeout"]
    F -- "responde" --> OK
    F -- "falla también" --> E["502 · llm-provider-error"]
    OK --> T["log <b>llm_call</b><br/><i>modelo · tokens · coste · latencia · fallback · cache_hit</i>"]
```

- **Reintentos y tiempo máximo.** Una llamada que falla se reintenta hasta `LLM_RETRIES` veces, y cada intento espera como mucho `LLM_TIMEOUT_SECONDS`.
- **Modelo de respaldo.** Si `LLM_MODEL` sigue fallando, la misma petición va a `LLM_FALLBACK_MODEL`, que puede ser de otro proveedor (`anthropic/claude-haiku-4-5`) o del mismo (`gpt-4o`). `model` y `provider` de la respuesta dicen quién contestó de verdad, y el coste se calcula con el precio de ese modelo.
- **Un modelo pedido en la petición no tiene respaldo.** Quien envía `"model": "gpt-4o"` quiere comparar ese modelo: recibe su respuesta o un error, no la de otro.
- **En streaming, el respaldo solo entra si todavía no se ha escrito nada.** Si el modelo falla al empezar, responde el de respaldo; si se corta a mitad de respuesta, el stream termina con un evento `error`: media estimación de un modelo no la continúa otro.
- **`reasoning_effort`** viaja a los modelos que razonan y LiteLLM lo descarta para los que no, en lugar de rechazar la petición.

El proveedor de un modelo se lee de su nombre: el prefijo si lo lleva (`anthropic/…`, `gemini/…`), `anthropic` para los `claude-…`, `openai` para los `gpt-…`, y `LLM_PROVIDER` en otro caso. Las claves son `OPENAI_API_KEY` y `ANTHROPIC_API_KEY`; para otro proveedor habría que añadir su clave a `app/config.py`.

Antes de todo esto, el wrapper mira si la pregunta ya está contestada en la [cache de respuestas](#cache-de-respuestas); si lo está, no se llama a ningún modelo.

Cada llamada deja en el log un evento `llm_call` con el modelo que respondió, el proveedor, si fue el respaldo, si salió de la cache, los tokens, el coste y la latencia; cada intento fallido deja un `llm_call_failed` con el tipo de error.

Comprobado contra OpenAI: llamada completa, streaming con tokens y `finish_reason` reales, `reasoning_effort` descartado por `gpt-4o-mini`, y respaldo forzado con un modelo principal que no existe. El respaldo hacia Anthropic llega al proveedor, pero no se ha visto completar una respuesta: la cuenta de prueba no tenía saldo.

### Cache de respuestas

Con `REDIS_URL` configurado, el wrapper guarda en Redis cada respuesta completa del modelo. Una pregunta idéntica a otra ya contestada se responde con lo guardado: no se llama al modelo, no hay tokens ni coste, y la respuesta llega en milisegundos en vez de en segundos.

```mermaid
flowchart LR
    S["llm_service<br/><i>prompt + conversación</i>"] --> K["<b>Clave</b><br/>sha256 de system prompt +<br/>conversación + modelo +<br/>max_tokens + reasoning_effort"]
    K --> Q{"¿está en<br/>Redis?"}
    Q -- "sí · cache_hit" --> H["Respuesta guardada<br/><i>0 tokens · 0 USD · milisegundos</i>"]
    Q -- "no" --> M["Modelo<br/><i>reintentos · respaldo</i>"]
    M --> W{"¿completa?<br/>finish_reason = stop"}
    W -- "sí" --> G["Se guarda<br/>CACHE_TTL_SECONDS"]
    W -- "no" --> N["No se guarda"]
    G --> R["Respuesta"]
    N --> R
    H --> R
```

- **Coincidencia exacta.** La clave es un hash de todo lo que se envía al modelo: el system prompt, la conversación entera, el modelo y los parámetros de generación. La misma transcripción con otra opción (`num_examples`, `preprocessing`, `model`) es otra pregunta, porque cambia el prompt o el modelo. No es una cache semántica: una coma de diferencia es otra clave.
- **Nada que invalidar a mano.** Cambiar un ejemplo o una instrucción cambia el system prompt y, con él, todas las claves: las respuestas antiguas dejan de encontrarse y caducan solas.
- **La conversación cuenta entera.** La misma pregunta de seguimiento ("¿y sin la app móvil?") en dos conversaciones distintas no comparte respuesta.
- **Solo se guardan respuestas completas.** Una respuesta cortada por `max_tokens` o vacía no se guarda: la siguiente petición vuelve a preguntar al modelo.
- **La cache vale para los dos endpoints.** `/estimate` y `/estimate/stream` comparten las claves. En streaming, una respuesta guardada llega en un solo evento `token`.
- **Con `two_phase` se guardan las dos llamadas**, la de extracción y la de estimación, cada una con su clave.
- **Una respuesta de la cache se reconoce**: `cache_hit` es `true`, `input_tokens` y `output_tokens` son `0` y `cost_usd` es `0.0`, así que no suma al gasto del día. La interfaz de chat lo avisa en el panel lateral, y el log lo recoge en `llm_call`.
- **Caducidad.** Cada respuesta vive `CACHE_TTL_SECONDS` (un día por defecto). Para vaciar la cache antes: `docker compose exec redis redis-cli --scan --pattern "estimation:*"` lista las claves, y `FLUSHDB` lo borra todo, incluido el gasto del día.
- **Redis es opcional y nunca rompe una petición.** Sin `REDIS_URL` no hay cache. Con Redis caído, cada consulta cuenta como fallo de cache, la escritura se descarta, la API avisa en el log (`cache_unavailable`) y la petición sigue su camino hacia el modelo, con medio segundo de espera como mucho.

El `docker-compose.yml` arranca un Redis que solo escucha en esta máquina (`127.0.0.1:6379`) y guarda sus datos en un volumen. La API y el chat siguen ejecutándose con `uv`, fuera de Docker.

La cache está comprobada con los tests, contra un Redis simulado en memoria (`fakeredis`). No se ha medido todavía contra un Redis real.

### Prompts en plantillas versionadas

El prompt de estimación no está escrito en el código: vive en plantillas [Jinja2](https://jinja.palletsprojects.com/), una carpeta por versión.

```
app/prompts/
├── loader.py
└── estimation/
    └── v1/
        ├── system.j2      # rol, tarifas, reglas y un bloque por cada elección de la petición
        ├── user.j2        # envuelve la descripción en <project_description>
        ├── examples.j2    # ejemplos few-shot; system.j2 lo incluye con {% include %}
        └── examples.json  # los datos de esos ejemplos: tareas, horas y tarifa
```

`render_estimation_prompt(request, version="v1")`, en `app/prompts/loader.py`, devuelve el par `(system, user)` listo para enviar al modelo como dos mensajes separados:

```mermaid
flowchart LR
    R["<b>EstimationRequest</b><br/>description<br/>project_type<br/>detail_level<br/>output_format"] --> L["<b>render_estimation_prompt</b><br/><i>app/prompts/loader.py</i><br/>Jinja2 · StrictUndefined"]
    V["<b>estimation/v1/</b><br/>system.j2 ← examples.j2<br/>user.j2<br/>examples.json"] --> L
    L --> S["<b>system</b><br/><i>depende solo de las tres elecciones:<br/>se repite de llamada en llamada</i>"]
    L --> U["<b>user</b><br/><i>la descripción, dentro de<br/>&lt;project_description&gt;</i>"]
    L -.-> G["log <b>prompt_rendered</b><br/><i>versión · huella de cada mensaje</i>"]
```

- **Los campos de la petición son las variables de la plantilla.** `system.j2` tiene un bloque condicional por `project_type`, otro por `output_format` y otro por `detail_level`; el usuario elige entre opciones cerradas y el prompt lo escribe el servicio.
- **La descripción solo viaja en el mensaje `user`.** El mensaje `system` no la contiene, así que es idéntico para todas las peticiones con las mismas tres elecciones, y el proveedor puede cachear ese prefijo.
- **Los ejemplos se escriben en el formato pedido.** `examples.j2` recorre `examples.json` y pinta cada estimación como tabla de fases, lista numerada o prosa, según `output_format`. Si los ejemplos fueran siempre una lista y las instrucciones pidieran una tabla, el modelo mezclaría los dos formatos. Costes y totales se calculan a partir de las horas y la tarifa de cada tarea.
- **`StrictUndefined`.** Una variable mal escrita en una plantilla hace fallar el render; no deja un hueco en el prompt.
- **Una versión es una carpeta y no se edita una vez en uso.** Cambiar el prompt es crear `v2/` al lado de `v1/`. Cada versión se carga desde su propia carpeta, así que sus plantillas se incluyen por nombre (`{% include "examples.j2" %}`) y copiar la carpeta no obliga a tocar rutas. Una versión que no existe es un error que nombra las que sí.
- **Cada render deja un evento `prompt_rendered` en el log**, con la versión y una huella (los 12 primeros caracteres del SHA-256) del mensaje `system` y del `user`: sirve para saber qué prompt exacto produjo una respuesta sin volcar el prompt al log.

Los tests de `tests/prompts/` comprueban el render, no al modelo: que la descripción queda dentro de su bloque, que cada elección añade su instrucción y solo la suya, que las 36 combinaciones renderizan sin dejar huecos y que los ejemplos usan las tarifas que da el prompt. Corren en menos de un segundo y no llaman a ninguna API. No dicen si el prompt produce buenas estimaciones: eso solo se sabe evaluando respuestas reales.

### Coste y presupuesto diario

Cada respuesta lleva `cost_usd`: el coste en USD de la petición, en `/estimate` y en el evento `done` del stream. Se calcula después de la llamada, con los tokens de entrada y de salida que informa el proveedor y una tabla de precios por millón de tokens (`app/services/costs.py`). Con `two_phase` incluye también la llamada de extracción, y si respondió el modelo de respaldo se usa su precio. No se cuentan tokens antes de llamar al modelo.

| Modelo | Entrada (USD por millón de tokens) | Salida (USD por millón de tokens) |
|---|---|---|
| `gpt-4o-mini` | 0,15 | 0,60 |
| `gpt-4o` | 2,50 | 10,00 |
| `claude-haiku-4-5` | 1,00 | 5,00 |

Un nombre con fecha, como `gpt-4o-mini-2024-07-18` o `claude-haiku-4-5-20251001`, usa el precio de su modelo base.

La API suma el coste de cada llamada al gasto del día. El día es UTC: el gasto vuelve a cero a las 00:00 UTC. Con `REDIS_URL` configurado, el gasto vive en Redis (clave `spend:⟨día⟩`): todos los procesos de la API comparten la misma cuenta y un reinicio no la pierde. Una respuesta servida desde la [cache](#cache-de-respuestas) cuesta cero y no suma. Sobre ese gasto hay dos umbrales, los dos globales: se fijan en la configuración y ninguna petición puede cambiarlos.

| Umbral | Variable | Qué vigila | Qué pasa al superarlo |
|---|---|---|---|
| Presupuesto diario | `DAILY_BUDGET_USD` | El gasto acumulado del día | Depende de `BUDGET_ACTION` |
| Aviso por respuesta cara | `COST_ALERT_USD` | El coste de una sola respuesta | Un aviso en el log (`expensive_response`). Nunca bloquea: la respuesta se devuelve igual |

Sin valor, el umbral no existe: sin `DAILY_BUDGET_USD` no se rechaza nada y sin `COST_ALERT_USD` no hay avisos.

`BUDGET_ACTION` decide qué ocurre cuando el gasto del día ha alcanzado el presupuesto:

- `block` (por defecto): la API deja de llamar al modelo y responde con un problema `429` hasta el día siguiente.
- `warn`: la API deja un aviso en el log (`daily_budget_exceeded`) en cada petición y sigue respondiendo. Sirve para saber cuándo se habría cortado sin cortar el servicio.

El presupuesto se comprueba antes de llamar al modelo, con lo que ya está gastado; lo que va a costar una llamada no se sabe hasta que termina. Por eso la llamada que cruza el límite se completa, y es la siguiente la que se rechaza: el gasto del día puede pasar del presupuesto en lo que cueste esa última llamada. Es el comportamiento buscado.

Con `block`, `POST /api/v1/estimate` responde:

```text
HTTP/1.1 429 Too Many Requests
Content-Type: application/problem+json
Retry-After: 30112
```

```json
{
  "type": "urn:estimador-cag:problem:budget-exceeded",
  "title": "The daily budget has been reached",
  "status": 429,
  "detail": "Spent 1.0003 USD today (UTC) of a daily budget of 1.0000 USD. No more calls to the model until 00:00 UTC.",
  "instance": "/api/v1/estimate"
}
```

`Retry-After` son los segundos que faltan para las 00:00 UTC. En `POST /api/v1/estimate/stream` el mismo objeto llega como evento `error`, el único del stream, y sin la cabecera, porque el estado HTTP ya es 200.

`GET /api/v1/usage` informa del gasto del día sin llamar al modelo:

```bash
curl http://127.0.0.1:8000/api/v1/usage
```

```json
{
  "day": "2026-12-01",
  "spent_usd": 0.0041,
  "budget_usd": 1.0,
  "budget_action": "block",
  "remaining_usd": 0.9959
}
```

`budget_usd` y `remaining_usd` son `null` si no hay presupuesto; `remaining_usd` nunca baja de cero. Es de solo lectura, y es lo que muestra la interfaz de chat en "Gasto de hoy".

Límites de esta versión:

- **Sin Redis, el gasto se guarda en memoria.** Vuelve a cero al reiniciar la API (también con cada recarga de `--reload`) y cada proceso lleva su propia cuenta: con varios workers, cada uno tendría su presupuesto.
- **Con Redis caído, el presupuesto se afloja.** Mientras Redis no responde, la API avisa en el log (`spend_store_unavailable`) y cuenta el gasto en memoria desde cero, en lugar de rechazar las peticiones.
- **La tabla de precios se mantiene a mano.** Los precios son los de la tabla de referencia del curso y no se han contrastado con los que publican hoy los proveedores. Si un proveedor cambia un precio, o se usa un modelo nuevo, hay que editar `PRICES` en `app/services/costs.py`.
- **Un modelo que no está en la tabla no tiene coste.** Su `cost_usd` es `null`, la API lo avisa en el log (`model_price_unknown`) y la llamada no suma al gasto del día, así que el presupuesto no la ve.
- **Solo cuentan las llamadas que acaban en una estimación.** Si el proveedor falla a mitad, o devuelve una respuesta vacía, la petición termina en error y sus tokens no se suman, aunque el proveedor los haya cobrado.
- **Peticiones simultáneas.** Varias peticiones que pasan la comprobación a la vez se completan todas, aunque entre ellas superen el presupuesto.

## Estructura del proyecto

```
estimador-cag/
├── app/
│   ├── main.py              # Aplicación FastAPI y endpoint /health
│   ├── config.py            # Configuración desde .env y logging (structlog)
│   ├── problems.py          # Respuestas de error en formato Problem Details
│   ├── routers/
│   │   └── estimations.py   # Endpoints HTTP
│   ├── schemas/
│   │   └── estimation.py    # Schemas de request y response
│   ├── prompts/
│   │   ├── loader.py        # Renderiza las plantillas de una versión (Jinja2)
│   │   └── estimation/v1/   # Plantillas y ejemplos de la versión 1 del prompt de estimación
│   ├── services/
│   │   ├── llm_service.py   # Construcción del prompt y orquestación de una estimación (completa o en streaming)
│   │   ├── llm_wrapper.py   # Única puerta a los modelos (LiteLLM): cache, reintentos, timeout y modelo de respaldo
│   │   ├── cache.py         # Cache de respuestas en Redis: clave, lectura y escritura
│   │   ├── redis_client.py  # Conexión a Redis que comparten la cache y el gasto del día
│   │   ├── costs.py         # Tabla de precios y coste de una llamada
│   │   ├── budget.py        # Gasto del día, presupuesto diario y aviso por respuesta cara
│   │   └── evaluation.py    # Validación de la estructura de una estimación
│   └── context/
│       ├── examples.json    # Estimaciones anteriores (datos)
│       └── examples.py      # Carga y renderizado de los ejemplos
├── docs/sesiones/            # Enunciado y criterios de aceptación de cada sesión
├── tests/
├── .env.example
├── docker-compose.yml       # Redis para desarrollo local
├── ui/
│   └── api_client.py        # Cliente HTTP de la API (SSE y Problem Details)
├── streamlit_app.py         # Interfaz de chat (Streamlit), cliente de la API
└── pyproject.toml
```

`routers/` gestiona HTTP, `schemas/` define los contratos de la API, `services/` contiene la lógica de negocio y `context/` guarda los datos estáticos que se inyectan en el prompt.

### Añadir ejemplos de contexto

Añade una entrada a `app/context/examples.json` con `meeting_summary`, `title`, `tasks`, `team` y `duration`. Cada tarea lleva `name`, `hours` y `rate` (EUR por hora del perfil que la hace). El coste de cada tarea y los totales de horas y de coste no se escriben: se calculan a partir de esos dos datos.

Los ejemplos están en `app/` y no en `tests/` porque son datos de ejecución: la aplicación los inyecta en el prompt en cada llamada. Los tests los reutilizan como datos de prueba, pero no son suyos.

## Sesiones del curso

El proyecto crece sesión a sesión. [docs/sesiones](docs/sesiones/README.md) guarda el enunciado de cada una y los criterios de aceptación de su rama, con la evidencia de cada criterio.

## Tests

```bash
uv run pytest
```

Los tests no llaman al LLM: sustituyen el servicio, el wrapper o LiteLLM por un doble, así que no necesitan API key ni consumen tokens. La interfaz de chat se prueba con `AppTest`, de Streamlit, sin abrir un navegador ni un servidor: habla por HTTP con la aplicación FastAPI en el mismo proceso, así que esos tests recorren interfaz, cliente, endpoint y formato SSE.

Hay además un test de evaluación que sí llama al proveedor configurado en `.env`. Solo se ejecuta si se pide:

```bash
RUN_LLM_EVAL=1 uv run pytest
```

## Contribuir

Las contribuciones son bienvenidas:

1. Abre un issue para comentar el cambio que propones.
2. Crea una rama a partir de `main`.
3. Añade tests para el comportamiento nuevo y comprueba que `uv run pytest` pasa.
4. Abre un pull request describiendo el cambio.

## Licencia

Este proyecto todavía no tiene una licencia definida. Hasta que se añada un archivo `LICENSE`, se aplican todos los derechos reservados.
