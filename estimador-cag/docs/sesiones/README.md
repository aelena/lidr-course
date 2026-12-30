# Sesiones

Cada sesión del curso se trabaja en su propia rama y deja aquí dos archivos:

```
docs/sesiones/
└── sesion-NN/
    ├── enunciado.md                # Lo que pide el ejercicio, tal como se recibió
    └── criterios-de-aceptacion.md  # Qué tiene que cumplir la rama para darla por terminada
```

## Rutina de cada sesión

1. **Rama.** Crear la rama de la sesión a partir de `estimador-cag`, con la anterior ya incorporada, y cambiar la rama en la URL del badge de tests.
2. **Enunciado.** Guardar el enunciado en `sesion-NN/enunciado.md` antes de escribir código.
3. **Criterios de aceptación.** Escribir `sesion-NN/criterios-de-aceptacion.md` con tres orígenes:
   - los criterios de éxito y requisitos del enunciado;
   - lo que añade la solución de referencia del curso para esa sesión (ver abajo), separando lo que se hace ahora de lo que se deja para la clase en vivo;
   - lo que se acuerde además.
4. **Trabajo.** Cada criterio se cierra con un commit propio y con un test que lo compruebe siempre que se pueda. El README del proyecto se actualiza en el mismo commit.
5. **Cierre.** La rama está terminada cuando todos los criterios no aplazados están cumplidos, con la evidencia anotada. Su pull request se incorpora a `estimador-cag` con "Create a merge commit", no con squash: con squash, la rama siguiente da conflictos falsos.

## Solución de referencia

El repositorio del curso se clona fuera del control de versiones, en `external/ai-engineering` (en la raíz del repo, excluido de git). Para la sesión `N` se comparan sus ramas `session_N` (ejercicio resuelto) y `session_N_live` (estado tras la clase):

```bash
git -C external/ai-engineering fetch origin
git -C external/ai-engineering diff --stat origin/session_<N-1>_live origin/session_N -- . ':!*uv.lock'
git -C external/ai-engineering show origin/session_N:estimator/<ruta>
```

Reglas de la comparación:

- Se lee, no se ejecuta ni se copia: el objetivo es comprobar que lo nuestro hace funcionalmente lo mismo y detectar lo que falte.
- Se compara por responsabilidad (endpoint con endpoint, servicio con servicio), no archivo a archivo: las estructuras no coinciden.
- Una solución distinta que cumple lo mismo no es una carencia. Lo que la referencia tiene y el enunciado no pide se anota y se decide: ahora, en la clase en vivo, o no.
- El nombre de las ramas del curso no es uniforme (`session_3`, `session_05_live`); conviene listarlas antes con `git -C external/ai-engineering branch -r`.

## Sesiones

| Sesión | Rama | Tema |
|---|---|---|
| [03](sesion-03/criterios-de-aceptacion.md) | `estimador-sesion03` | Interfaz de chat en Streamlit y streaming |
| [04](sesion-04/criterios-de-aceptacion.md) | `estimador-sesion04` | Formulario tipado, prompts en plantillas Jinja2 versionadas, salida estructurada, guardrails y cache semántica |
| [05](sesion-05/criterios-de-aceptacion.md) | `estimador-sesion05` | Conversaciones con memoria, adjuntos PDF y Word |
| [06](sesion-06/criterios-de-aceptacion.md) | `estimador-sesion06` | Prueba de carga del CAG: dónde empieza a romperse |
