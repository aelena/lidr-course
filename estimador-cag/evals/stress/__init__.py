"""Prueba de carga del CAG: hasta dónde aguanta meterlo todo en el contexto.

- `scenarios`: las conversaciones y los hechos que no deberían olvidarse. Puro.
- `fixtures/build_pdfs`: los adjuntos, de tamaño calibrado y siempre iguales.
- `metrics`: los presupuestos y la deriva de la memoria. Puro.
- `run`: habla con la API y escribe un CSV con una fila por turno. Es el borde impuro.
- `report`: convierte ese CSV en las tablas de `REPORT.md`.
"""
