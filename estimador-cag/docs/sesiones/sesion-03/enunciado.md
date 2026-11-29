# Sesión 03 · Enunciado

> Texto del ejercicio tal como se recibió el 2026-11-25, con el formato ordenado. Rama: `estimador-sesion03`.

Vamos a añadir un frontend en Streamlit para dotar al proyecto de una interfaz conversacional web. La idea es que, al final, debe ser posible pegar una transcripción de reunión en una interfaz de chat y ver la estimación generada por el LLM en streaming, sin necesidad de usar curl, Postman ni Swagger.

Lo primero es tener un fichero Python (`streamlit_app.py`) en la raíz del proyecto, que podamos ejecutar con `streamlit run streamlit_app.py`. La interfaz de chat (con `st.chat_message` y `st.chat_input`) debe permitir al usuario escribir o pegar una transcripción de reunión. La aplicación debe enviar ese texto al LLM, reutilizando la lógica de llamada que ya existe.

## Requisitos

- El historial de la conversación debe mantenerse visible durante la sesión (usa `st.session_state`).
- El system prompt debe ser el mismo que se usa en el endpoint CAG (estimador de software).
- La API key no debe estar hardcodeada, como ya ocurría en la versión anterior del código.
- La respuesta debe llegar en streaming token a token, con `st.write_stream` o con un patrón de placeholder + delta.
- Añadir un panel opcional colapsable (`st.sidebar`) donde el usuario pueda ver (no editar):
  - el system prompt;
  - el contexto estático inyectado, es decir, las estimaciones de ejemplo que alimentan el CAG en cada request;
  - las métricas básicas de la última llamada: modelo utilizado, tokens de entrada, tokens de salida y tiempo de respuesta.

## Criterios de éxito

Consideramos esta versión completa cuando:

- [ ] `streamlit run streamlit_app.py` abre una interfaz de chat en el navegador.
- [ ] Puedes pegar una transcripción de reunión y recibes una estimación de software.
- [ ] La conversación persiste en pantalla (puedes hacer varias preguntas seguidas).
- [ ] La respuesta se muestra en streaming, no de golpe.
- [ ] La API key se lee desde `.env` o `st.secrets`, no está en el código.

## Documentación de referencia

- Streamlit chat elements: <https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps>
- SDK del proveedor (OpenAI o Anthropic): documentación de streaming.
- Streamlit secrets management: <https://docs.streamlit.io/develop/concepts/connections/secrets-management>
