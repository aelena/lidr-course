# Sesión 06 · Criterios de aceptación

Rama `estimador-sesion06`. Enunciado: [enunciado.md](enunciado.md). Referencia del curso: rama `session_06` de `external/ai-engineering`, que trae el andamiaje y un informe sin cifras, revisada el 2026-12-30.

Estados: ✅ cumplido · ⏳ pendiente · 🎓 aplazado a la clase en vivo.

## Del enunciado

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| E1 | Cada `POST /sessions/{id}/estimate` emite un único evento `turn_observed` con los 13 campos | ⏳ | |
| E2 | Tres perfiles de 20 turnos (crece, pivota, se contradice) con sus hechos por recordar | ⏳ | |
| E3 | PDFs sintéticos deterministas de 5, 20, 50 y 100 KB, generados y no versionados | ⏳ | |
| E4 | `LatencyBudgetMetric`, `CostBudgetMetric` y `MemoryDriftMetric` con `MetricResult` y tests: una que pasa, una que falla y un caso límite | ⏳ | |
| E5 | `python -m evals.stress.run`, con `--http` o en el mismo proceso, deja un CSV de 50 filas o más: una por turno, con los campos de `turn_observed` y una columna por métrica | ⏳ | |
| E6 | `REPORT.md` con la tabla resumen, las tres curvas en tabla y los dos párrafos de lectura con afirmaciones cuantitativas | ⏳ | |
| E7 | `REPORT.md` y `results.csv` en el repositorio | ⏳ | |

## Acordados además

| ID | Criterio | Estado | Evidencia |
|---|---|---|---|
| A1 | El CAG no se toca: solo se observa. Ninguna constante ni prompt cambia | ⏳ | |
| A2 | Las cifras del informe salen del CSV con un programa, no a mano | ⏳ | |

## Aplazado

| ID | Criterio | Estado |
|---|---|---|
| D1 | Clase en vivo: RAG comparado con esta línea base | 🎓 |
