# mergemill (resumen en castellano)

**Fábrica de software autoalojada: convierte issues de GitHub en pull requests revisados mediante una cadena de agentes, con cualquier modelo y con topes de gasto. Está construida sobre su propio harness de agentes, independiente del modelo, que también puedes usar directamente.**

Etiquetas una issue con `mergemill` y se ejecuta esta cadena: un *planner* escribe el plan, un *coder* lo implementa, un *tester* ejecuta tus tests (y le devuelve los fallos al coder) y uno o varios *reviewers* hacen una revisión adversarial. Si un reviewer bloquea, sus hallazgos vuelven al coder durante un número limitado de rondas de corrección. Si todo pasa, se abre un PR en borrador con el plan, los cambios, los tests, las rondas de revisión y el coste por etapa. Si algo falla, se publica un comentario en la issue y no se abre ningún PR.

Estado: **v0.3, temprana.** La fábrica y el harness funcionan de punta a punta y están cubiertos por tests sin red, pero aún no se han usado mucho con repositorios y modelos reales.

## El harness

Todos los agentes de mergemill corren sobre un único runtime, `mergemill.harness`: lo que Claude Code es para Claude, pero para cualquier modelo que soporte LiteLLM. El planner, el coder y el reviewer de la fábrica son tres configuraciones de ese runtime, y también puedes usarlo por separado, desde Python o desde la línea de comandos, sin issue ni PR.

- **Un runtime para cualquier modelo**: un único bucle de llamadas a herramientas y un esquema de herramientas independiente del proveedor. Tolera argumentos mal formados, herramientas desconocidas, respuestas vacías y llamadas escritas como JSON en el texto. Usa el mismo `BudgetGuard` y la misma compactación de contexto que la fábrica.
- **Registro de herramientas**: cada herramienta se declara una sola vez (nombre, esquema JSON, función y tipo de efecto: `read`, `write`, `exec` o `network`). Incluye herramientas integradas para listar, leer (por rangos de líneas), buscar, escribir y parchear ficheros y ejecutar comandos, y puedes añadir las tuyas con un decorador de Python o como comandos en `factory.yaml`.
- **Permisos**: para cada agente puedes permitir o denegar herramientas y tipos de efecto, restringir rutas y comandos, y elegir un modo: `auto` (desatendido, para la fábrica), `ask` (la CLI pide confirmación s/n antes de escribir o ejecutar) o `readonly`. Una llamada denegada le llega al modelo como error, y además queda registrada en el log y en la traza.
- **Hooks**: `pre_tool`, `post_tool`, `on_stop` y `on_budget_warning`, como funciones de Python o comandos de shell. Un comando de shell recibe el evento en JSON por stdin; si un `pre_tool` termina con un código distinto de cero, la llamada se bloquea y su stderr es el motivo que ve el modelo.
- **Instrucciones del proyecto y skills**: `AGENTS.md` (y `MERGEMILL.md`) se añaden al prompt de sistema. Las skills de `skills/` son ficheros markdown con front matter: en el prompt solo van su nombre y su descripción, y el agente carga el contenido con `load_skill` cuando lo necesita.
- **Subagentes**: `spawn_agent` lanza un agente hijo con su propio modelo, un subconjunto de las herramientas del padre, un contexto limpio y su propia parte del presupuesto, y solo devuelve su respuesta final. La profundidad está limitada.
- **Trazas y replay**: cada ejecución escribe `.mergemill/traces/<run_id>.jsonl` (mensajes, llamadas a herramientas, resultados, tokens, coste, tiempos y decisiones de permisos). `mergemill trace show` la muestra como una línea de tiempo, y un backend de replay la vuelve a ejecutar de forma determinista sin llamar a ningún modelo.

```python
from mergemill.harness import Runtime

rt = Runtime.for_repo(".")
agent = rt.agent("agent", model="ollama/qwen2.5-coder:32b", mode="readonly")
result = agent.run("¿Dónde se reintentan las llamadas HTTP fallidas?")
print(result.text, result.cost)
```

```bash
mergemill agent "Renombra get_user a fetch_user" --repo . --model openai/gpt-4o --mode ask
mergemill chat --repo .
mergemill trace show <run_id> --repo .
mergemill trace replay <run_id> --repo .
```

Novedades de la 0.3:

- **El harness** (arriba), en `mergemill/harness/`.
- **Las etapas de la fábrica son ahora configuraciones del harness** (perfiles `planner`, `coder` y `reviewer`, cada uno con su modelo, sus herramientas y su modo de permisos). Lo que se envía al modelo no cambia, salvo que ahora incluye `AGENTS.md` si existe, y todas las claves de configuración de la 0.2 siguen funcionando.
- **Nueva sección `harness:`** en `factory.yaml` (opcional; documentada en `factory.example.yaml`).
- **Nuevos comandos**: `mergemill agent`, `mergemill chat` y `mergemill trace show|list|replay`.
- **Cada ejecución de la fábrica escribe una traza**, que se puede reproducir con `ReplayBackend`.

Qué la diferencia:

1. **Cualquier modelo y uno distinto por etapa** (vía LiteLLM): Anthropic, OpenAI, Gemini, Ollama, vLLM...
2. **Autoalojada**: corre en tu servidor o en tu runner de GitHub Actions.
3. **Control de gasto de serie**: topes por ejecución, por issue y por día; contabilidad de tokens y coste por etapa en SQLite; parada dura; `--dry-run` que estima el coste antes de ejecutar.
4. **Pipeline como código** en `factory.yaml`.

Cambios de la 0.2:

- **Contexto y coste del coder bajo control.** Se conservan íntegros el prompt de sistema, la tarea/plan y los últimos `context.keep_last_turns` turnos de herramientas. Los resultados más antiguos se sustituyen por un resumen determinista de una línea (`read_file app.py -> 120 lines (omitted)`) sin llamar al modelo, y cada resultado tiene un tope de `context.max_tool_result_chars` caracteres. El peor caso de un bucle largo pasa de cuadrático a casi lineal.
- **Herramienta `search_code`** (búsqueda por regex dentro del workspace, que respeta la denylist y tiene un límite de resultados) y **`read_file` con rango de líneas**.
- **Modo "revisar y corregir"** (`review.mode: fix`, el nuevo valor por defecto, con `review.max_fix_rounds`). Los hallazgos (mensaje, fichero, línea y severidad) vuelven al coder, se repiten los tests y después todos los reviewers. Si sigue bloqueado tras las rondas, el estado es `blocked` y no se abre PR. Cada ronda cuenta para el presupuesto, y el PR enumera las rondas y lo que se corrigió. `review.mode: block` mantiene el comportamiento de la 0.1.
- **Sandbox opcional con Docker** (`sandbox.mode: docker`; por defecto `host`). Los comandos del agente y los tests se ejecutan con `docker run --rm --network=none`, con el repo montado en `/work`, imagen configurable y límites de CPU y memoria, y sin reenviar variables de entorno del host. Si Docker no está disponible, se detiene con un error claro antes de gastar nada.
- **Estimación** actualizada: con `factory.example.yaml`, el peor caso con la forma de la 0.1 baja de ~26,05 a ~13,71 EUR. Con las 2 rondas de corrección por defecto es ~41,10 EUR (sin compactación serían ~78 EUR). En todos los casos, el tope de 1,50 EUR por ejecución corta antes.

Uso rápido:

```bash
pip install -e .
cp factory.example.yaml /ruta/a/tu/repo/factory.yaml
mergemill validate --repo /ruta/a/tu/repo   # modelos, modo de revisión, contexto, sandbox y harness
mergemill estimate --repo /ruta/a/tu/repo
mergemill run --repo /ruta/a/tu/repo --issue 42 --dry-run
mergemill run --repo /ruta/a/tu/repo --issue 42
mergemill spend
mergemill agent "Explica cómo se compila el proyecto" --repo /ruta/a/tu/repo --mode readonly
```

La documentación completa (arquitectura, seguridad, configuración del harness, roadmap) está en [README.md](README.md). Licencia: Apache-2.0.
