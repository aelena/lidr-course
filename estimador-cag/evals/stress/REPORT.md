# Dónde se rompe mi CAG

Prueba de carga del estimador antes de introducir RAG. Las tablas las calcula `evals/stress/report.py` a partir de los CSV de esta carpeta; el texto es la lectura de esos datos.

| | |
|---|---|
| Fecha y modelo | 2026-12-30, `gpt-4o-mini` para todo (estimación, hechos y resumen) |
| Carga | 3 escenarios × 5 tamaños de adjunto × 3 repeticiones × 20 turnos = 900 turnos, 12 conversaciones a la vez |
| Resultado | 900 turnos terminados, ninguno repetido; 2,35 USD y unos 25 minutos |
| Presupuestos por turno | 8.000 ms y 0,002 USD, fijados antes de medir |
| Configuración | La de siempre: `MAX_TURNS=6`, `MAX_ATTACHMENT_CHARS=60000`. Redis apagado, salvo en la medida de las caches |

**En tres frases.** La memoria aguanta los 20 turnos; lo que se rompe es la **latencia**, con una mediana por encima de 8 segundos desde el turno 4. No la causa el tamaño del contexto sino lo que el modelo **escribe**, que crece con el proyecto. El contexto se paga en **coste** y, con adjuntos por encima de 60.000 caracteres, en contenido que no se llega a leer.

## 1. Resumen

<!-- tabla:resumen -->

| Escenario | KB | Turnos | P50 ms | P95 ms | Coste USD | En plazo | En coste | Cache exacta | Cache semántica | Memoria | Alcanzable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| growing | 0 | 60 | 14.735 | 32.996 | 0,0929 | 12 % | 78 % | 0 % | 0 % | 100 % | 100 % |
| growing | 5 | 60 | 18.087 | 38.446 | 0,1260 | 0 % | 37 % | 0 % | 0 % | 100 % | 100 % |
| growing | 20 | 60 | 17.895 | 36.585 | 0,1533 | 2 % | 23 % | 0 % | 0 % | 100 % | 100 % |
| growing | 50 | 60 | 20.544 | 40.602 | 0,2155 | 2 % | 0 % | 0 % | 0 % | 100 % | 100 % |
| growing | 100 | 60 | 18.796 | 26.039 | 0,2219 | 2 % | 0 % | 0 % | 0 % | 100 % | 100 % |
| pivot | 0 | 60 | 14.031 | 30.746 | 0,0896 | 5 % | 92 % | 0 % | 0 % | 100 % | 100 % |
| pivot | 5 | 60 | 17.185 | 31.977 | 0,1187 | 0 % | 45 % | 0 % | 0 % | 98 % | 100 % |
| pivot | 20 | 60 | 17.392 | 36.753 | 0,1484 | 0 % | 27 % | 0 % | 0 % | 100 % | 100 % |
| pivot | 50 | 60 | 17.144 | 35.769 | 0,2051 | 0 % | 0 % | 0 % | 0 % | 100 % | 100 % |
| pivot | 100 | 60 | 17.607 | 24.512 | 0,2179 | 0 % | 0 % | 0 % | 0 % | 100 % | 100 % |
| contradiction | 0 | 60 | 12.875 | 32.233 | 0,0861 | 15 % | 93 % | 0 % | 0 % | 92 % | 100 % |
| contradiction | 5 | 60 | 16.748 | 37.808 | 0,1151 | 2 % | 48 % | 0 % | 0 % | 92 % | 100 % |
| contradiction | 20 | 60 | 17.224 | 36.823 | 0,1477 | 0 % | 27 % | 0 % | 0 % | 92 % | 100 % |
| contradiction | 50 | 60 | 16.613 | 37.686 | 0,1997 | 2 % | 0 % | 0 % | 0 % | 92 % | 100 % |
| contradiction | 100 | 60 | 16.391 | 23.237 | 0,2125 | 5 % | 0 % | 0 % | 0 % | 92 % | 100 % |

<!-- /tabla -->

- **P50 y P95** son del turno entero, que es lo que espera el cliente: la estimación, apuntar los hechos y resumir.
- **Memoria** es el recall medio del fact-tracker: qué parte de los hechos de turnos anteriores sigue en el resumen, las anclas o los metadatos (`MemoryDriftMetric`). **Alcanzable** cuenta además los que aún viajan en su mensaje original, dentro de la ventana.
- **Las caches** salen a cero porque en esta campaña están apagadas: con ellas, las repeticiones medirían Redis y no el CAG. Van aparte, en el apartado 4.

## 2. Las tres curvas

### Latencia frente a tokens

<!-- tabla:latencia -->

| `tokens_in` | Turnos | Estimación P50 ms | Turno P50 ms | Turno P95 ms | Tokens de salida P50 | En plazo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–2.999 | 14 | 5.554 | 7.538 | 15.068 | 264 | 71 % |
| 3.000–4.499 | 55 | 6.571 | 9.315 | 14.175 | 352 | 18 % |
| 4.500–5.999 | 98 | 8.112 | 12.875 | 19.335 | 466 | 0 % |
| 6.000–8.999 | 200 | 10.849 | 17.832 | 37.670 | 634 | 0 % |
| 9.000–13.999 | 185 | 12.884 | 20.945 | 40.004 | 761 | 1 % |
| 14.000–17.999 | 164 | 9.995 | 13.888 | 23.275 | 519 | 3 % |
| 18.000 o más | 184 | 13.354 | 20.798 | 37.686 | 733 | 0 % |

<!-- /tabla -->

La curva sube, baja y vuelve a subir, así que los tokens de entrada no la explican. Los turnos con más de 14.000 tokens son los primeros de las conversaciones con adjuntos grandes: leen mucho y escriben poco, y tardan menos que otros con la mitad de contexto. Separando las dos cosas con un ajuste lineal:

<!-- tabla:motores -->

|  | ms por cada 1.000 tokens | Correlación con la latencia |
| --- | ---: | ---: |
| Tokens que lee | 17 | 0,27 |
| Tokens que escribe | 19.306 | 0,64 |

<!-- /tabla -->

### Coste acumulado frente a turno

USD de una conversación hasta cada turno. Las tres primeras columnas son sin adjuntos.

<!-- tabla:coste -->

| Turno | growing | pivot | contradiction | los tres, 100 KB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0,0007 | 0,0007 | 0,0009 | 0,0030 |
| 3 | 0,0024 | 0,0025 | 0,0026 | 0,0087 |
| 6 | 0,0054 | 0,0057 | 0,0057 | 0,0181 |
| 10 | 0,0111 | 0,0116 | 0,0111 | 0,0323 |
| 15 | 0,0200 | 0,0202 | 0,0191 | 0,0516 |
| 20 | 0,0310 | 0,0299 | 0,0287 | 0,0725 |

<!-- /tabla -->

Turno a turno, sin adjuntos:

<!-- tabla:turnos -->

| Turno | `tokens_in` | Tokens de salida P50 | Estimación P50 ms | Hechos y resumen P50 ms | Turno P50 ms | Turno P95 ms | Coste USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.914 | 264 | 5.827 | 1.736 | 7.538 | 12.984 | 0,00079 |
| 3 | 3.305 | 296 | 5.950 | 2.026 | 7.799 | 12.553 | 0,00088 |
| 6 | 4.402 | 370 | 7.415 | 2.386 | 9.755 | 14.175 | 0,00112 |
| 10 | 5.435 | 452 | 8.002 | 5.383 | 13.369 | 19.335 | 0,00153 |
| 15 | 6.227 | 620 | 10.922 | 7.484 | 19.584 | 27.663 | 0,00182 |
| 20 | 7.095 | 763 | 14.965 | 10.222 | 24.965 | 41.597 | 0,00215 |

<!-- /tabla -->

### Memoria frente a N

<!-- tabla:memoria -->

| Turno | Nombre del proyecto | Hechos, growing | Hechos, pivot | Hechos, contradiction | Alcanzables |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 100 % | 100 % | 100 % | 100 % | 100 % |
| 3 | 100 % | 100 % | 98 % | 100 % | 100 % |
| 6 | 100 % | 100 % | 99 % | 80 % | 100 % |
| 10 | 100 % | 100 % | 100 % | 88 % | 100 % |
| 15 | 100 % | 100 % | 100 % | 100 % | 100 % |
| 20 | 100 % | 100 % | 100 % | 100 % | 100 % |

<!-- /tabla -->

Hechos que han desaparecido del todo al llegar al turno 20:

<!-- tabla:perdidos -->

Ninguno, en ninguna conversación.

<!-- /tabla -->

## 3. Lo que falla sin avisar

**Turnos sin estimación.** El servicio respondió `200`, pero el modelo dijo que no podía estimar y no devolvió ninguna fase:

<!-- tabla:vacios -->

| Escenario | Turno | Adjunto | Sin estimación |
| --- | ---: | ---: | ---: |
| contradiction | 14 | 0 KB | 2 de 3 |

<!-- /tabla -->

El mensaje es «Leeremos el estado de las máquinas de sus PLC de Siemens». Una conversación de más, fuera del CSV, volvió a fallar en el mismo punto. Enviado como segundo turno de una conversación, el mismo mensaje dio una estimación con fases 8 veces de 8. En el turno siguiente la estimación vuelve entera, así que quien no mire ese turno no se entera.

**Hechos que cambian.** El recall solo dice si el hecho vigente está. Aquí se ve si el que dejó de valer se ha ido, y dónde está cada uno.

<!-- tabla:sustituidos -->

| Momento | Hecho | Tecnologías | Alcance | Anclas | Resumen |
| --- | ---: | ---: | ---: | ---: | ---: |
| pivot, turno 5 | React | 0 % | 0 % | 0 % | 0 % |
| pivot, turno 5 | Flutter | 100 % | 100 % | 0 % | 0 % |
| pivot, turno 6 | React | 0 % | 0 % | 0 % | 0 % |
| pivot, turno 6 | Flutter | 100 % | 100 % | 0 % | 0 % |
| pivot, turno 10 | React | 0 % | 0 % | 0 % | 100 % |
| pivot, turno 10 | Flutter | 100 % | 100 % | 0 % | 0 % |
| pivot, turno 13 | React | 0 % | 0 % | 0 % | 0 % |
| pivot, turno 13 | Flutter | 100 % | 100 % | 0 % | 100 % |
| pivot, turno 14 | React | 0 % | 0 % | 0 % | 0 % |
| pivot, turno 14 | Flutter | 100 % | 100 % | 0 % | 100 % |
| pivot, turno 20 | React | 0 % | 0 % | 0 % | 0 % |
| pivot, turno 20 | Flutter | 100 % | 100 % | 0 % | 100 % |
| contradiction, turno 8 | 30.000 | 0 % | 0 % | 0 % | 0 % |
| contradiction, turno 8 | 80.000 | 0 % | 0 % | 0 % | 0 % |
| contradiction, turno 9 | 30.000 | 0 % | 0 % | 100 % | 100 % |
| contradiction, turno 9 | 80.000 | 0 % | 0 % | 0 % | 0 % |
| contradiction, turno 10 | 30.000 | 0 % | 0 % | 100 % | 100 % |
| contradiction, turno 10 | 80.000 | 0 % | 0 % | 0 % | 0 % |
| contradiction, turno 13 | 30.000 | 0 % | 0 % | 100 % | 100 % |
| contradiction, turno 13 | 80.000 | 0 % | 0 % | 0 % | 0 % |
| contradiction, turno 14 | 30.000 | 0 % | 0 % | 100 % | 0 % |
| contradiction, turno 14 | 80.000 | 0 % | 0 % | 100 % | 100 % |
| contradiction, turno 20 | 30.000 | 0 % | 0 % | 100 % | 0 % |
| contradiction, turno 20 | 80.000 | 0 % | 0 % | 100 % | 100 % |

<!-- /tabla -->

- **El pivote sale bien.** React desaparece de las tecnologías en el mismo turno en que se descarta. Solo queda un tiempo en el resumen, que se escribe con los turnos antiguos.
- **La contradicción, no.** `ProjectMetadata` no tiene un campo para el presupuesto. En los turnos 9 a 13 la memoria afirma que está cerrado en 30.000 euros, en las anclas y en el resumen, y los 80.000 vigentes solo están en la ventana. Desde el 14 las anclas guardan los dos importes, uno detrás de otro, y nada marca el primero como superado.

Las dos son la degradación silenciosa del enunciado: ninguna de las tres métricas las ve. La latencia y el coste de un turno sin estimación son incluso mejores.

## 4. Adjuntos, ráfagas y caches

La primera estimación, con el mismo mensaje y distinto adjunto. Cada pliego lleva cinco requisitos con nombre propio, repartidos por su longitud; las tres últimas columnas dicen cuántos aparecen en la estimación.

<!-- tabla:adjuntos -->

| Adjunto | Caracteres leídos | `tokens_in` | P50 ms | P95 ms | Coste USD | Requisitos usados, turno 1 | turno 10 | turno 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 KB | 0 | 2.914 | 7.538 | 12.984 | 0,00079 | — | — | — |
| 5 KB | 5.272 | 3.811 | 8.907 | 14.596 | 0,00119 | 64 % | 84 % | 87 % |
| 20 KB | 20.017 | 6.985 | 9.541 | 11.475 | 0,00176 | 78 % | 96 % | 96 % |
| 50 KB | 50.275 | 14.968 | 9.880 | 13.119 | 0,00297 | 78 % | 91 % | 91 % |
| 100 KB | 60.000 | 15.517 | 9.482 | 16.397 | 0,00299 | 60 % | 60 % | 60 % |

<!-- /tabla -->

El de 100 KB se corta en 60.000 caracteres: los dos requisitos del final no llegan al modelo en ningún turno, y su techo es el 60 %. El servicio avisa del corte (`truncated`), pero la estimación sale igual de segura.

El mismo primer turno con varias conversaciones a la vez, medido desde el cliente:

<!-- tabla:rafagas -->

| A la vez | Turnos | P50 ms | P95 ms | Máximo ms | Reintentos |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 5.309 | 7.732 | 7.732 | 0 |
| 5 | 20 | 5.471 | 8.279 | 9.748 | 0 |
| 10 | 30 | 5.481 | 7.530 | 8.154 | 0 |
| 20 | 40 | 7.618 | 8.522 | 8.720 | 0 |

<!-- /tabla -->

Los tres escenarios repetidos con Redis encendido, seis turnos cada uno:

<!-- tabla:caches -->

| Repetición | Turnos | Exacta | Semántica | P50 ms | Coste USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 18 | 0 % | 0 % | 7.160 | 0,0161 |
| 2 | 18 | 83 % | 0 % | 1.755 | 0,0061 |
| 3 | 18 | 100 % | 0 % | 1.791 | 0,0037 |

<!-- /tabla -->

La cache exacta acierta cuando se repite la conversación entera, algo raro fuera de una prueba. La semántica no acierta nunca aquí, por diseño: solo actúa en la primera pregunta de una conversación, y un mensaje idéntico lo resuelve antes la exacta. Un acierto no baja de los casi dos segundos que cuesta apuntar los hechos, que se pregunta siempre.

## 5. Lectura: dónde empieza a romperse mi CAG y por qué

**La dimensión que domina es la latencia, y se rompe pronto.** Sin adjuntos, la mediana pasa de 7,5 s en el turno 1 a 13,4 s en el 10 y a 25,0 s en el 20. Desde el turno 7, ninguno de los 630 turnos de la campaña cabe en 8 segundos. El P95 ya no cabía en el primero (13,0 s). La memoria, en cambio, no se rompe: el nombre del proyecto sigue ahí en el 100 % de los turnos y ningún hecho desaparece del todo. La causa no es que el contexto esté lleno. Cada 1.000 tokens que el modelo **lee** añaden unos 17 ms, y cada 1.000 que **escribe**, unos 19 segundos. En el turno 20 escribe casi el triple que en el 1 (763 frente a 264), porque reescribe la estimación entera de un proyecto que no deja de crecer. A eso se suman las dos preguntas pequeñas, hechos y resumen, que van una detrás de otra y pasan de 1,7 a 10,2 s: el alcance también se reescribe completo en cada turno. El coste crece más despacio: el turno 20 cuesta 2,7 veces lo que el 1, y una conversación de 20 turnos, 0,03 USD.

**RAG se justifica por los adjuntos, no por la velocidad.** Un pliego de 50 KB viaja en los 20 turnos y sube la conversación de 0,030 a 0,069 USD, 2,3 veces más, y desde ese tamaño ningún turno cabe en 0,002 USD. Con 100 KB aparece el límite de verdad: el documento se corta en 60.000 caracteres y el 40 % de sus requisitos no llega nunca al modelo, por muchos turnos que pasen. Ese es mi caso límite para saltar a RAG: **documentación que no cabe en `MAX_ATTACHMENT_CHARS`**, o que cabe pero se reenvía entera en cada turno de una conversación larga. Recuperar solo los fragmentos que hacen falta debería acercar el coste al de los 5 KB (0,040 USD) y dar acceso al final del documento. Lo que no espero que arregle es la latencia: quitar 12.000 tokens de entrada ahorraría unos 0,2 s de 25. Para eso habría que escribir menos, por ejemplo devolver solo las fases que cambian o preguntar hechos y resumen a la vez. Tampoco arregla la contradicción del presupuesto: es un hecho sin campo propio en la memoria, no un problema de búsqueda. Son predicciones, y es lo que toca comprobar en la clase.

## 6. Qué no dice esta prueba

- **No encuentra el límite de la memoria, solo dice que está más allá de 20 turnos** con mensajes de una frase y un hecho por mensaje. Lo primero que debería llenarse es el alcance, que se corta en 2.000 caracteres. En una conversación aparte de `growing` llegó a 1.176 en el turno 20, unos 55 más por turno: a ese ritmo toparía hacia el turno 35. Es una extrapolación de una sola conversación.
- **Recordar un hecho no es usarlo bien.** `MemoryDriftMetric` busca palabras en la memoria; no comprueba que la estimación les haga caso.
- **Los turnos sin estimación se deducen** de sus tokens de salida (72 y 95, cuando ningún otro turno baja de 213), porque el CSV no guarda las fases. En la conversación de más sí se comprobó.
- **El ajuste de la latencia explica una parte de su variación**, no toda: el proveedor no tarda siempre lo mismo. La diferencia entre leer y escribir, de mil veces, es mucho mayor que ese ruido. Los P95 salen de 60 turnos por fila y se mueven bastante; que 100 KB tenga mejor P95 que 50 KB es ruido, no una ventaja.
- **Son tres repeticiones** de conversaciones escritas a mano, con un modelo y en una mañana. El coste sale de la tabla de precios y no descuenta la cache de prefijos de OpenAI.

## 7. Cómo repetirla

```bash
REDIS_URL= uv run uvicorn app.main:app --port 8000      # sin cache; no usar --reload

uv run python -m evals.stress.run --http http://127.0.0.1:8000 \
    --scenarios growing,pivot,contradiction --attachment-sizes 0,5,20,50,100 \
    --repeats 3 --concurrency 12 --output evals/stress/results.csv

# Ráfagas: lo mismo con --concurrency 1, 5, 10 y 20 (y 6, 20, 30 y 40 repeticiones)
uv run python -m evals.stress.run --http http://127.0.0.1:8000 --scenarios growing \
    --attachment-sizes 0 --turns 1 --concurrency 20 --repeats 40 \
    --output evals/stress/results-burst-20.csv

# Caches: contra una API con Redis y una base vacía
uv run python -m evals.stress.run --http http://127.0.0.1:8000 --attachment-sizes 0 \
    --turns 6 --repeats 3 --concurrency 3 --output evals/stress/results-cache.csv

uv run python -m evals.stress.report                    # reescribe las tablas de este informe
```

Las tres métricas están en `evals/stress/metrics.py` y no en `evals/metrics.py` porque leen un turno (`turn_observed`) y la foto de una conversación, no una estimación. Las cifras de cada turno llegan en la propia respuesta (`observation` y `session`): así son del mismo instante y no hay que casar líneas del log.
