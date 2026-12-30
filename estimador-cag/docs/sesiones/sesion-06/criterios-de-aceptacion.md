# Sesión 06 · Criterios de aceptación

Rama `estimador-sesion06`. Enunciado: [enunciado.md](enunciado.md). Referencia del curso: rama `session_06` de `external/ai-engineering`, que trae el andamiaje y un informe sin cifras, revisada el 2026-12-30.

Estados: ✅ cumplido · ⏳ pendiente · 🎓 aplazado a la clase en vivo.

## Del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| E1 | Cada `POST /sessions/{id}/estimate` emite un único evento `turn_observed` con los 13 campos | ✅ | `observe` en `app/services/conversation.py`; `test_each_turn_leaves_one_event_with_all_its_figures`. Lleva además `attempts` y `estimation_ms` |
| E2 | Tres perfiles de 20 turnos (crece, pivota, se contradice) con sus hechos por recordar | ✅ | `evals/stress/scenarios.py`; `test_each_scenario_has_twenty_turns_and_a_fact_in_each`. Los N de 1, 3, 6 y 10 son los primeros turnos de los de 20 |
| E3 | PDFs sintéticos deterministas de 5, 20, 50 y 100 KB, generados y no versionados | ✅ | `evals/stress/fixtures/build_pdfs.py`; `test_an_attachment_has_its_size_and_every_planted_requirement`, `test_the_same_attachment_is_always_the_same_file` |
| E4 | `LatencyBudgetMetric`, `CostBudgetMetric` y `MemoryDriftMetric` con `MetricResult` y tests: una que pasa, una que falla y un caso límite | ✅ | `evals/stress/metrics.py`; `tests/test_stress_metrics.py` |
| E5 | `python -m evals.stress.run`, con `--http` o en el mismo proceso, deja un CSV de 50 filas o más: una por turno, con los campos de `turn_observed` y una columna por métrica | ✅ | `evals/stress/run.py`; `tests/test_stress_runner.py`. La campaña dejó 900 filas |
| E6 | `REPORT.md` con la tabla resumen, las tres curvas en tabla y los dos párrafos de lectura con afirmaciones cuantitativas | ✅ | `evals/stress/REPORT.md` |
| E7 | `REPORT.md` y `results.csv` en el repositorio | ✅ | Los dos en `evals/stress/`, con los CSV de ráfagas y de cache |

## Acordados además

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| A1 | El CAG no se toca: solo se observa. Ninguna constante ni prompt cambia | ✅ | En `app/` solo se han añadido `TurnObservation`, `observe` y su evento |
| A2 | Las cifras del informe salen del CSV con un programa, no a mano | ✅ | `evals/stress/report.py` escribe las tablas; `tests/test_stress_report.py` |

## Diferencias conscientes con la referencia y el enunciado

- **Los presupuestos son del turno entero.** La referencia mide solo la llamada de la estimación. Aquí `latency_ms` y `cost_usd` incluyen apuntar los hechos y resumir, que es lo que espera y paga el cliente: en el turno 20 son 10 de los 25 segundos.
- **El runner no consulta `GET /sessions/{id}`** ni lee el log: la respuesta de cada turno ya trae las cifras y la foto de la conversación.
- **La campaña se ejecuta sin caches** y su tasa de aciertos se mide aparte. En la referencia las conversaciones no usan cache.
- **La métrica de memoria busca palabras enteras** y admite varias grafías. Por subcadenas, "WhatsApp" contaría como "SAP". Se distingue además un hecho que falta en la memoria de uno que ya no está en ningún sitio.
- **Los adjuntos llevan requisitos plantados** a distintas alturas, para medir cuánto del documento se usa. Los de la referencia repiten un párrafo.
- **Se mide qué pasa con el hecho sustituido**, no solo si está el nuevo.
- **Sin el `evals/` de la sesión 05** (16 casos golden y sus tres métricas), que el enunciado da por hecho: aquí no se había construido y el entregable no lo usa. Solo está `MetricResult`.

## Aplazado

| ID | Criterio | Estado |
|---|---|---|
| D1 | Clase en vivo: RAG comparado con esta línea base | 🎓 |
