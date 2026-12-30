"""Form interface for the estimator.

Describe a project, choose its type, the level of detail and the layout, and
watch how far the model is until the estimation arrives. The form produces a
typed request: the user never writes the prompt. The interface is an HTTP client
of the API: it holds no API key and never calls the LLM itself. Start the API first, then run this from the
project folder:

    uv run uvicorn app.main:app
    uv run streamlit run streamlit_app.py
"""

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from streamlit.delta_generator import DeltaGenerator
from streamlit.errors import StreamlitSecretNotFoundError

from ui import api_client
from ui.api_client import ApiError, EstimationStream

BASE_URL_SETTING = "ESTIMATOR_API_BASE_URL"

st.set_page_config(page_title="Estimador CAG", page_icon="📐")


def api_base_url() -> str:
    """Where the API is: the environment (or .env), then Streamlit secrets, then the default."""
    load_dotenv()
    if url := os.getenv(BASE_URL_SETTING):
        return url
    try:
        return str(st.secrets.get(BASE_URL_SETTING, api_client.DEFAULT_BASE_URL))
    except StreamlitSecretNotFoundError:  # no secrets.toml
        return api_client.DEFAULT_BASE_URL


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", ".")


def seconds(milliseconds: int) -> str:
    return f"{milliseconds / 1000:.1f} s".replace(".", ",")


def usd(amount: float, decimals: int = 4) -> str:
    return f"{amount:.{decimals}f} USD".replace(".", ",")


MASKED = {"email": "correos", "phone": "teléfonos", "iban": "cuentas", "card": "tarjetas", "id": "DNI/NIE"}


def show_notes(call: dict[str, Any]) -> None:
    """What the guards did to the request or could not get from the model."""
    if call["masked"]:
        found = ", ".join(f"{MASKED.get(kind, kind)} ({n})" for kind, n in call["masked"].items())
        st.info(f"Se han ocultado datos personales antes de enviar la descripción al modelo: {found}.")
    if call["warnings"]:
        st.warning("La estimación no cumple del todo lo pedido. " + "; ".join(call["warnings"]))


def progress_note(progress: dict[str, int]) -> str:
    """What the page says while the model writes: {"attempt": 1, "phases": 3}."""
    phases = progress["phases"]
    written = f"{phases} {'fase escrita' if phases == 1 else 'fases escritas'}"
    correcting = f"Corrigiendo la estimación (intento {progress['attempt']})"
    return f"{correcting if progress['attempt'] > 1 else 'Escribiendo la estimación'}: {written}…"


def show_metrics(panel: DeltaGenerator, context: dict[str, Any], call: dict[str, Any] | None) -> None:
    """Fill the metrics panel with the last call, or with what the next one will use."""
    with panel.container():
        st.subheader("Última llamada")
        if call is None:
            st.markdown(f"**Modelo:** `{context['model']}` ({context['provider']})")
            st.caption("Todavía no se ha llamado al modelo en esta sesión.")
            return
        st.markdown(f"**Modelo:** `{call['model']}` ({call['provider']})")
        st.markdown(f"**Versión del prompt:** `{call['prompt_version']}`")
        if call.get("cache_hit"):
            st.info(
                "Servida desde la cache: no se ha llamado al modelo."
                if call["cache"] == "exact"
                else "Servida desde la cache: es la estimación de otra descripción del mismo "
                f"proyecto (similitud {call['similarity']:.2f})."
            )
        left, right = st.columns(2)
        left.metric("Tokens de entrada", thousands(call["input_tokens"]))
        right.metric("Tokens de salida", thousands(call["output_tokens"]))
        left.metric("Tiempo total", seconds(call["latency_ms"]))
        right.metric("Primer token", seconds(call["first_token_ms"]))
        # A call to one estimation costs fractions of a cent, hence the five decimals.
        # Outside the columns: half the sidebar is too narrow for the figure.
        cost = call.get("cost_usd")
        st.metric("Coste", "sin precio" if cost is None else usd(cost, 5))
        if call["attempts"] > 1:
            st.caption(f"El modelo necesitó {call['attempts']} intentos; las cifras los suman todos.")


def show_usage(panel: DeltaGenerator, usage: dict[str, Any]) -> None:
    """Fill the spend panel: what the API has spent today against its daily budget."""
    spent, budget = usage["spent_usd"], usage["budget_usd"]
    with panel.container():
        st.subheader("Gasto de hoy")
        if budget is None:
            st.markdown(f"**{usd(spent)}**")
            st.caption("Día UTC, todas las llamadas a la API. Sin presupuesto diario configurado.")
            return
        st.markdown(f"**{usd(spent)}** de {usd(budget, 2)}")
        st.progress(min(spent / budget, 1.0) if budget else 1.0)
        st.caption("Día UTC, todas las llamadas a la API. Lo informa `GET /api/v1/usage`.")
        if spent >= budget:
            st.warning(
                "Presupuesto diario alcanzado: la API rechaza las llamadas hasta las 00:00 UTC."
                if usage["budget_action"] == "block"
                else "Presupuesto diario superado: la API avisa en su log y sigue respondiendo."
            )


def show_context(panel: DeltaGenerator, context: dict[str, Any]) -> None:
    """Read-only view of what a request with the current choices sends before the description."""
    system_prompt, examples = context["system_prompt"], context["examples"]

    with panel.container():
        st.subheader("Qué recibe el modelo")
        st.caption(
            f"Solo lectura. Prompt `{context['prompt_version']}`, renderizado por la API "
            "para las opciones de la última estimación (`GET /api/v1/context`)."
        )
        with st.expander(f"System prompt ({thousands(len(system_prompt))} caracteres)"):
            st.code(system_prompt, language=None, wrap_lines=True)
        with st.expander(f"Ejemplos incluidos ({len(examples)} estimaciones)"):
            st.caption(
                "Estimaciones anteriores que viajan dentro del system prompt, escritas "
                "en el formato de salida elegido."
            )
            for number, example in enumerate(examples, start=1):
                st.markdown(
                    f"**{number}. {example['title']}** · {example['total_hours']} horas · "
                    f"{thousands(example['total_cost_eur'])} EUR"
                )
                st.caption(example["description"])


def new_estimation() -> None:
    st.session_state.estimation = None
    st.session_state.last_call = None


st.title("Estimador CAG")
st.caption(
    "Describe el proyecto y elige cómo quieres la estimación. El prompt lo escribe "
    "el servicio a partir de estas opciones, calibrado con proyectos anteriores."
)

client = api_client.http_client(api_base_url())
# Streamlit reruns this script on every interaction; the last estimation lives
# in the session state, which survives the reruns of one browser session.
estimation: dict[str, Any] | None = st.session_state.setdefault("estimation", None)
st.session_state.setdefault("last_call", None)
try:
    context = api_client.fetch_context(client, **(estimation["choices"] if estimation else {}))
    usage = api_client.fetch_usage(client)
except ApiError as error:
    st.error(str(error))
    st.button("Reintentar")  # any click reruns the script
    st.stop()

with st.sidebar:
    # Placeholders, so the panels can be replaced as soon as a stream ends.
    metrics_panel = st.empty()
    show_metrics(metrics_panel, context, st.session_state.last_call)
    st.divider()
    usage_panel = st.empty()
    show_usage(usage_panel, usage)
    st.divider()
    context_panel = st.empty()
    show_context(context_panel, context)
    st.divider()
    st.caption(f"API: `{client.base_url}`")
    st.button("Nueva estimación", on_click=new_estimation)

shortest, longest = api_client.DESCRIPTION_LENGTH
with st.form("estimation_form"):
    description = st.text_area(
        "Descripción del proyecto",
        height=180,
        max_chars=longest,
        placeholder="Qué quiere el cliente: objetivos, funcionalidades principales, restricciones…",
        help=f"Entre {shortest} y {thousands(longest)} caracteres.",
    )
    project_type = st.selectbox(
        "Tipo de proyecto",
        api_client.PROJECT_TYPES,
        format_func=api_client.PROJECT_TYPES.get,
    )
    detail_level = st.radio(
        "Nivel de detalle",
        api_client.DETAIL_LEVELS,
        index=1,
        format_func=api_client.DETAIL_LEVELS.get,
        horizontal=True,
    )
    output_format = st.radio(
        "Formato de salida",
        api_client.OUTPUT_FORMATS,
        format_func=api_client.OUTPUT_FORMATS.get,
        horizontal=True,
    )
    prompt_version = st.selectbox(
        "Versión del prompt",
        context["prompt_versions"],
        help="Las plantillas con las que la API escribe el prompt. La primera es la de por defecto.",
    )
    submitted = st.form_submit_button("Generar estimación", type="primary")

if submitted:
    request = api_client.estimation_request(description, project_type, detail_level, output_format)
    choices = {**api_client.choices_of(request), "prompt_version": prompt_version}
    status = st.empty()
    stream = EstimationStream(
        client, request, prompt_version, lambda progress: status.caption(progress_note(progress))
    )
    try:
        # Writes the text as the API sends it; the request starts here.
        text = st.write_stream(stream)
    except ApiError as error:
        # A failed request replaces nothing: the last estimation is not kept on screen either.
        st.session_state.estimation = None
        st.error(f"No se pudo generar la estimación. {error}")
    else:
        st.session_state.estimation = {"request": request, "choices": choices, "text": text.strip()}
        st.session_state.last_call = stream.result
        show_metrics(metrics_panel, context, stream.result)
        show_notes(stream.result)
    status.empty()
    # The spend has changed if the model was called, and the prompt if the choices did.
    try:
        show_usage(usage_panel, api_client.fetch_usage(client))
        show_context(context_panel, api_client.fetch_context(client, **choices))
    except ApiError:
        pass  # the panels keep what they had
elif estimation:
    st.markdown(estimation["text"])
    show_notes(st.session_state.last_call)
