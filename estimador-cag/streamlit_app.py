"""Chat interface for the estimator.

Paste a meeting transcription and watch the software estimation arrive token
by token. The interface is an HTTP client of the API: it holds no API key and
never calls the LLM itself. Start the API first, then run this from the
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


def show(message: dict[str, str]) -> None:
    content = message["content"]
    with st.chat_message(message["role"]):
        # Two trailing spaces keep the line breaks of a pasted transcription.
        st.markdown(content.replace("\n", "  \n") if message["role"] == "user" else content)


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", ".")


def seconds(milliseconds: int) -> str:
    return f"{milliseconds / 1000:.1f} s".replace(".", ",")


def usd(amount: float, decimals: int = 4) -> str:
    return f"{amount:.{decimals}f} USD".replace(".", ",")


def show_metrics(panel: DeltaGenerator, context: dict[str, Any], call: dict[str, Any] | None) -> None:
    """Fill the metrics panel with the last call, or with what the next one will use."""
    with panel.container():
        st.subheader("Última llamada")
        if call is None:
            st.markdown(f"**Modelo:** `{context['model']}` ({context['provider']})")
            st.caption("Todavía no se ha llamado al modelo en esta sesión.")
            return
        st.markdown(f"**Modelo:** `{call['model']}` ({call['provider']})")
        if call.get("cache_hit"):
            st.info("Servida desde la cache: no se ha llamado al modelo.")
        left, right = st.columns(2)
        left.metric("Tokens de entrada", thousands(call["input_tokens"]))
        right.metric("Tokens de salida", thousands(call["output_tokens"]))
        left.metric("Tiempo de respuesta", seconds(call["latency_ms"]))
        right.metric("Primer token", seconds(call["first_token_ms"]))
        # A call to one estimation costs fractions of a cent, hence the five decimals.
        cost = call.get("cost_usd")
        left.metric("Coste", "sin precio" if cost is None else usd(cost, 5))
        if call["finish_reason"] not in ("stop", "end_turn"):
            st.warning(f"Respuesta incompleta: el modelo paró por `{call['finish_reason']}`.")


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


def show_context(context: dict[str, Any]) -> None:
    """Read-only view of what every call sends before the conversation."""
    system_prompt, examples = context["system_prompt"], context["examples"]

    st.subheader("Qué recibe el modelo")
    st.caption("Solo lectura. Lo informa la API en `GET /api/v1/context`.")
    with st.expander(f"System prompt ({thousands(len(system_prompt))} caracteres)"):
        st.code(system_prompt, language=None, wrap_lines=True)
    with st.expander(f"Contexto estático inyectado ({len(examples)} estimaciones)"):
        st.caption(
            "Estimaciones anteriores que viajan dentro del system prompt en cada "
            "llamada: son el cache de CAG."
        )
        for number, example in enumerate(examples, start=1):
            st.markdown(
                f"**{number}. {example['title']}** · {example['total_hours']} horas · "
                f"{thousands(example['total_cost_eur'])} EUR"
            )
            st.caption(example["meeting_summary"])
            st.code(example["estimation"], language="markdown", wrap_lines=True)


def new_conversation() -> None:
    st.session_state.messages = []
    st.session_state.last_call = None


st.title("Estimador CAG")
st.caption(
    "Pega la transcripción de una reunión con el cliente y recibe una estimación "
    "calibrada con proyectos anteriores. Después puedes seguir preguntando sobre ella."
)

client = api_client.http_client(api_base_url())
try:
    context = api_client.fetch_context(client)
    usage = api_client.fetch_usage(client)
except ApiError as error:
    st.error(str(error))
    st.button("Reintentar")  # any click reruns the script
    st.stop()

# Streamlit reruns this script on every interaction; the conversation lives in
# the session state, which survives the reruns of one browser session.
messages: list[dict[str, str]] = st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_call", None)

with st.sidebar:
    # A placeholder, so the metrics can be replaced as soon as a stream ends.
    metrics_panel = st.empty()
    show_metrics(metrics_panel, context, st.session_state.last_call)
    st.divider()
    usage_panel = st.empty()
    show_usage(usage_panel, usage)
    st.divider()
    show_context(context)
    st.divider()
    st.caption(f"API: `{client.base_url}`")
    st.button("Nueva conversación", on_click=new_conversation)

for message in messages:
    show(message)

if prompt := st.chat_input("Pega aquí la transcripción de la reunión"):
    show({"role": "user", "content": prompt})
    stream = EstimationStream(client, prompt, history=messages)
    with st.chat_message("assistant"):
        try:
            # Writes each fragment as the API sends it; the request starts here.
            answer = st.write_stream(stream)
        except ApiError as error:
            # The failed turn is not stored, so the history stays in user/assistant pairs.
            st.error(f"No se pudo generar la estimación. {error}")
        else:
            messages += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer.strip()},
            ]
            st.session_state.last_call = stream.result
            show_metrics(metrics_panel, context, stream.result)
    # The spend has changed if the model was called; a spent budget shows here too.
    try:
        show_usage(usage_panel, api_client.fetch_usage(client))
    except ApiError:
        pass  # the panel keeps the figures it had
