"""Interfaz del estimador: una conversación sobre un proyecto, a través de un formulario.

Se cuenta lo que quiere el cliente, se adjuntan sus documentos y se elige cómo se
escribe la estimación. Cada mensaje después del primero cambia el proyecto, y la
estimación es la del proyecto tal como queda. La barra lateral enseña lo que el
servicio ha apuntado sobre él.

La interfaz es un cliente HTTP de la API: no tiene ninguna API key, nunca escribe
el prompt y nunca llama ella misma al LLM. Primero se arranca la API y después
esto, desde la carpeta del proyecto:

    uv run uvicorn app.main:app
    uv run streamlit run streamlit_app.py
"""

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from ui import api_client
from ui.api_client import ApiError, EstimationStream

BASE_URL_SETTING = "ESTIMATOR_API_BASE_URL"

st.set_page_config(page_title="Estimador CAG", page_icon="📐")


def api_base_url() -> str:
    """Dónde está la API: el entorno (o .env), los secrets de Streamlit o el valor por defecto."""
    load_dotenv()
    if url := os.getenv(BASE_URL_SETTING):
        return url
    try:
        return str(st.secrets.get(BASE_URL_SETTING, api_client.DEFAULT_BASE_URL))
    except StreamlitSecretNotFoundError:  # no hay secrets.toml
        return api_client.DEFAULT_BASE_URL


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", ".")


def seconds(milliseconds: int) -> str:
    return f"{milliseconds / 1000:.1f} s".replace(".", ",")


def usd(amount: float, decimals: int = 4) -> str:
    return f"{amount:.{decimals}f} USD".replace(".", ",")


MASKED = {"email": "correos", "phone": "teléfonos", "iban": "cuentas", "card": "tarjetas", "id": "DNI/NIE"}


def show_notes(call: dict[str, Any]) -> None:
    """Lo que las guardas hicieron con la petición o no consiguieron del modelo."""
    if call["masked"]:
        found = ", ".join(f"{MASKED.get(kind, kind)} ({n})" for kind, n in call["masked"].items())
        st.info(f"Se han ocultado datos personales antes de enviar el texto al modelo: {found}.")
    if call["warnings"]:
        st.warning("La estimación no cumple del todo lo pedido. " + "; ".join(call["warnings"]))
    if not call["memory_updated"]:
        st.warning("No se han podido apuntar los datos del proyecto de este mensaje: siguen los de antes.")


DECISIONS = {
    "accept": "aceptada",
    "iterate": "devuelta con sus defectos",
    "synthesize": "sin más rondas",
    "unreviewed": "no se pudo revisar",
}


def show_review(review: dict[str, Any]) -> None:
    """La auditoría de una estimación revisada: qué encontró el crítico en cada borrador."""
    rounds, chosen = review["rounds"], review["chosen_round"]
    drafts = f"{len(rounds)} {'borrador' if len(rounds) == 1 else 'borradores'}"
    title = {
        "accept": f"Revisión crítica: superada ({drafts})",
        "synthesize": f"Revisión crítica: con reservas (el mejor de {drafts})",
        "unreviewed": "Revisión crítica: no se pudo hacer",
    }[review["decision"]]
    with st.expander(title):
        for number, step in enumerate(rounds, start=1):
            mark = " · **es la que ves**" if number == chosen else ""
            st.markdown(
                f"**Ronda {number}** · {thousands(step['total_hours'])} horas · "
                f"{DECISIONS[step['decision']]}{mark}"
            )
            for issue in step["issues"] or []:
                st.caption(f"{issue['field']}: {issue['problem']}")


def progress_note(progress: dict[str, int]) -> str:
    """Lo que dice la página mientras el modelo escribe: {"attempt": 1, "phases": 3}."""
    if "round" in progress:
        return f"Revisando la estimación (ronda {progress['round']})…"
    phases = progress["phases"]
    written = f"{phases} {'fase escrita' if phases == 1 else 'fases escritas'}"
    correcting = f"Corrigiendo la estimación (intento {progress['attempt']})"
    return f"{correcting if progress['attempt'] > 1 else 'Escribiendo la estimación'}: {written}…"


# Por qué se escribe para ese lector, con el nombre que da la API a la regla que decidió.
WHY = {
    "explicit": "elegido en el formulario",
    "inherited": "como en el mensaje anterior",
    "executive_reader": "el cliente dice quién lo va a leer",
    "developer_reader": "el cliente dice quién lo va a leer",
    "pm_reader": "el cliente dice quién lo va a leer",
    "nda_detected": "hay un acuerdo de confidencialidad",
    "regulatory_context": "hay normativa que cumplir",
    "technical_audience": "el mensaje usa términos técnicos",
    "small_team": "el equipo es de una o dos personas",
}


def show_project(session: dict[str, Any]) -> None:
    """Lo que recuerda el servicio: los hechos del proyecto, sus documentos y la ventana."""
    facts, unknown = session["project_metadata"], "—"
    st.subheader("Memoria del proyecto")
    st.markdown(f"**Nombre:** {facts['project_name'] or unknown}")
    size = facts["assumed_team_size"]
    st.markdown(f"**Equipo:** {f'{size} personas' if size and size > 1 else size and '1 persona' or unknown}")
    technologies = " ".join(f"`{name}`" for name in facts["mentioned_technologies"])
    st.markdown(f"**Tecnologías:** {technologies or unknown}")
    st.markdown(f"**Alcance:** {facts['agreed_scope'] or unknown}")
    audience = session["audience"]
    why = f" ({WHY.get(audience['rule'], audience['rule'])})" if audience["rule"] != "default" else ""
    st.markdown(f"**Se escribe para:** {api_client.TIERS[audience['tier']]}{why}")
    for document in session["documents"]:
        how = (
            "lo lee el modelo"
            if document["route"] == "upload"
            else f"{thousands(document['chars'])} caracteres"
        )
        cut = ", leído solo en parte" if document["truncated"] else ""
        st.markdown(f"📄 {document['name']} ({how}{cut})")
    kept, total = session["turns_in_history"], session["turns"]
    st.caption(
        f"Historial: {kept} de {session['max_turns']} turnos."
        + (f" De {total} en total: los más antiguos ya no viajan al modelo; queda su resumen." if total > kept else "")
    )
    if session["agreements"]:
        st.markdown("**Compromisos** (literales)")
        st.markdown("\n".join(f"> {text}\n" for text in session["agreements"]))
    if session["summary"]:
        with st.expander("Resumen de los turnos anteriores"):
            st.write(session["summary"])


def show_metrics(context: dict[str, Any], call: dict[str, Any] | None) -> None:
    """La última llamada, o lo que usará la próxima."""
    st.subheader("Última llamada")
    if call is None:
        st.markdown(f"**Modelo:** `{context['model']}` ({context['provider']})")
        st.caption("Todavía no se ha llamado al modelo en esta conversación.")
        return
    st.markdown(f"**Modelo:** `{call['model']}` ({call['provider']})")
    st.markdown(f"**Versión del prompt:** `{call['prompt_version']}`")
    if call["cache_hit"]:
        st.info(
            "Servida desde la cache: la estimación no se ha vuelto a pedir al modelo."
            if call["cache"] == "exact"
            else "Servida desde la cache: es la estimación de otra descripción del mismo "
            f"proyecto (similitud {call['similarity']:.2f})."
        )
    left, right = st.columns(2)
    left.metric("Tokens de entrada", thousands(call["input_tokens"]))
    right.metric("Tokens de salida", thousands(call["output_tokens"]))
    left.metric("Tiempo total", seconds(call["latency_ms"]))
    right.metric("Primer token", seconds(call["first_token_ms"]))
    # Una llamada cuesta fracciones de céntimo: de ahí los cinco decimales.
    # Fuera de las columnas: en media barra lateral no cabe la cifra.
    cost = call["cost_usd"]
    st.metric(
        "Coste", "sin precio" if cost is None else usd(cost, 5),
        help="El de la estimación, su revisión si la hubo y el de apuntar los datos del proyecto.",
    )  # fmt: skip
    if call["attempts"] > 1:
        st.caption(f"El modelo necesitó {call['attempts']} intentos; las cifras los suman todos.")


def show_usage(usage: dict[str, Any]) -> None:
    """Lo que la API ha gastado hoy frente a su presupuesto diario."""
    spent, budget = usage["spent_usd"], usage["budget_usd"]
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
    """El system prompt del próximo mensaje, con las últimas opciones y en solo lectura."""
    system_prompt, examples = context["system_prompt"], context["examples"]
    st.subheader("Qué recibe el modelo")
    st.caption(
        f"Solo lectura. Prompt `{context['prompt_version']}`, tal como lo recibirá el próximo "
        "mensaje con las últimas opciones. Termina con la memoria del proyecto."
    )
    with st.expander(f"System prompt ({thousands(len(system_prompt))} caracteres)"):
        st.code(system_prompt, language=None, wrap_lines=True)
    with st.expander(f"Ejemplos incluidos ({len(examples)} estimaciones)"):
        st.caption("Estimaciones anteriores que viajan dentro del system prompt.")
        for number, example in enumerate(examples, start=1):
            st.markdown(
                f"**{number}. {example['title']}** · {example['total_hours']} horas · "
                f"{thousands(example['total_cost_eur'])} EUR"
            )
            st.caption(example["description"])


def show_turn(turn: dict[str, Any]) -> None:
    """Lo que se dijo en un turno y la estimación que recibió."""
    with st.chat_message("user"):
        st.text(turn["transcript"])
        if turn["files"]:
            st.caption("Adjuntos: " + ", ".join(turn["files"]))
    st.markdown(turn["text"])
    show_notes(turn["call"])
    if turn["call"]["review"]:
        show_review(turn["call"]["review"])


def summary_of(number: int, turn: dict[str, Any]) -> str:
    """Una línea para un turno que ya no es el último."""
    said = " ".join(turn["transcript"].split())
    estimation = turn["call"]["estimation"]
    return (
        f"Turno {number} · {said[:60]}{'…' if len(said) > 60 else ''} · "
        f"{thousands(estimation['total_hours'])} horas · {thousands(estimation['total_cost_eur'])} EUR"
    )


def new_conversation() -> None:
    """Olvidar esta conversación; la página empieza otra cuando vuelve a ejecutarse."""
    for key in ("session_id", "turns", "choices", "error"):
        st.session_state.pop(key, None)
    st.session_state.form_number = st.session_state.get("form_number", 0) + 1


st.title("Estimador CAG")
st.caption(
    "Cuenta el proyecto y elige cómo quieres la estimación. Después, sigue: cada mensaje "
    "añade, cambia o corrige, y la estimación es la del proyecto tal como queda."
)

client = api_client.http_client(api_base_url())
state = st.session_state
# Streamlit vuelve a ejecutar este script en cada interacción; lo que tiene que durar vive en
# el session state. Cada turno: lo que se dijo, los archivos, el texto y lo que trajo `done`.
state.setdefault("turns", [])
state.setdefault("choices", {})
state.setdefault("form_number", 0)  # otro número, otro formulario: así es como se vacía
try:
    if "session_id" in state:
        try:
            session = api_client.fetch_session(client, state.session_id)
        except ApiError as error:
            if error.status != 404:
                raise
            # Vivía en la memoria de la API. Lo que se ve no se pierde, pero ella no lo sabe.
            del state["session_id"]
            state.choices = {}
            st.warning(
                "La API ya no recuerda esta conversación: caducó o se reinició. Se ha empezado "
                "otra; lo que ves debajo no forma parte de ella."
            )
    if "session_id" not in state:
        state.session_id = api_client.create_session(client)
        session = api_client.fetch_session(client, state.session_id)
    context = api_client.fetch_context(client, session_id=state.session_id, **state.choices)
    usage = api_client.fetch_usage(client)
except ApiError as error:
    st.error(str(error))
    st.button("Reintentar")  # cualquier clic vuelve a ejecutar el script
    st.stop()

turns = state.turns
with st.sidebar:
    show_project(session)
    st.button("Nueva conversación", on_click=new_conversation)
    st.divider()
    show_metrics(context, turns[-1]["call"] if turns and session["turns"] else None)
    st.divider()
    show_usage(usage)
    st.divider()
    show_context(context)
    st.divider()
    st.caption(f"API: `{client.base_url}`")

shortest, longest = api_client.TRANSCRIPT_LENGTH
with st.form("estimation_form"):
    transcript = st.text_area(
        "Qué cambia en el proyecto" if session["turns"] else "Transcripción o descripción del proyecto",
        key=f"transcript_{state.form_number}",
        height=120,
        max_chars=longest,
        placeholder=(
            "«Al final, sin pagos», «añadid un panel de administración»…"
            if session["turns"]
            else "Qué quiere el cliente: objetivos, funcionalidades principales, restricciones…"
        ),
        help=f"Entre {shortest} y {thousands(longest)} caracteres.",
    )
    files = st.file_uploader(
        "Documentos del proyecto",
        key=f"files_{state.form_number}",
        type=api_client.ATTACHMENT_TYPES,
        accept_multiple_files=True,
        max_upload_size=api_client.ATTACHMENT_MB,
        help="Especificaciones, propuestas… en PDF o Word. Valen para toda la conversación: "
        "no hace falta volver a adjuntarlos.",
    )
    left, right = st.columns(2)
    project_type = left.selectbox(
        "Tipo de proyecto",
        api_client.PROJECT_TYPES,
        format_func=api_client.PROJECT_TYPES.get,
    )
    prompt_version = right.selectbox(
        "Versión del prompt",
        context["prompt_versions"],
        help="Las plantillas con las que la API escribe el prompt. La primera es la de por defecto.",
    )
    detail_level = left.radio(
        "Nivel de detalle",
        api_client.DETAIL_LEVELS,
        index=1,
        format_func=api_client.DETAIL_LEVELS.get,
        horizontal=True,
    )
    output_format = right.radio(
        "Formato de salida",
        api_client.OUTPUT_FORMATS,
        format_func=api_client.OUTPUT_FORMATS.get,
        horizontal=True,
    )
    tier = right.selectbox(
        "Para quién se escribe",
        api_client.TIERS,
        format_func=api_client.TIERS.get,
        help="Cambia el vocabulario, no las horas. En automático se deduce de la conversación.",
    )
    review = st.checkbox(
        "Revisión crítica",
        help="Un segundo modelo coteja la estimación con lo que pide el cliente y, si falta o "
        "sobra algo, se vuelve a escribir. Tarda y cuesta más.",
    )
    submitted = st.form_submit_button("Generar estimación", type="primary")

if submitted:
    choices = {
        "project_type": project_type,
        "detail_level": detail_level,
        "output_format": output_format,
        "prompt_version": prompt_version,
    }
    status = st.empty()
    stream = EstimationStream(
        client,
        state.session_id,
        transcript.strip(),
        [(file.name, file.getvalue()) for file in files],
        lambda progress: status.caption(progress_note(progress)),
        tier=tier,
        review="true" if review else "",
        **choices,
    )
    state.error = None
    try:
        # La petición empieza aquí. El texto llega antes de que se apunten los hechos.
        text = st.write_stream(stream)
    except ApiError as error:
        # El formulario conserva lo que tenía, para corregirlo o para volver a intentarlo.
        state.error = f"No se pudo generar la estimación. {error}"
    else:
        state.choices = choices
        state.form_number += 1
        turns.append(
            {
                "transcript": transcript.strip(),
                "files": [file.name for file in files],
                "text": text.strip(),
                "call": stream.result,
            }
        )
    st.rerun()  # para que toda la página enseñe la conversación después de este turno

if state.get("error"):
    st.error(state.error)
if turns:
    show_turn(turns[-1])
    for number, turn in reversed([*enumerate(turns, start=1)][:-1]):
        with st.expander(summary_of(number, turn)):
            show_turn(turn)
