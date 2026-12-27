# The stategraph format, version 1

The complete reference for machine authors. The contract behind it is
`docs/stategraph_design.md` §2–§4; this file must never contradict it. One machine that
uses every element below: `showcase` (`stategraph_get_machine(machine_id="showcase")`).

Contents: 1 Files · 2 Top-level keys · 3 States · 4 Transitions · 5 Activities ·
6 Python and templates · 7 Events · 8 Errors · 9 Purity and data · 10 Counters,
limits, time · 11 Agent template vars · 12 Reuse · 13 Validation

---

## 1. Files

A machine is one YAML file `<id>.yaml` in a machine root. Next to it may sit:

- a **companion module** (`python: <file>.py`) whose public functions the machine's
  code can call;
- the machines it **imports** (`imports:`);
- a layout sidecar `<id>.layout.json` (editor positions; the engine never reads it).

Machine roots, searched in order (the first root that has an id wins):
`data/stategraph/machines` (writable, where `stategraph_save_machine` writes, not
versioned) and `src/plugins*/*/machines` (shipped with a plugin, versioned). A save writes
the whole tree or nothing, as UTF-8 with LF line endings on every OS; the versions it returns
are those a later `stategraph_get_machine` reports.

Unknown keys are errors everywhere, so a typo never silently drops behaviour. There is
no `on`, `yes` or `no` key, so YAML 1.1 readers cannot corrupt a file.

---

## 2. Top-level keys

| Key | Type | Req. | Meaning |
|---|---|---|---|
| `stategraph` | `1` | yes | Format version: the integer `1`. Other values are refused, `true` and `1.0` too. |
| `id` | name | yes | Machine id, unique across all roots; the file is `<id>.yaml`. |
| `title`, `description` | string | | Shown in the panel and the catalog. |
| `notes` | name → text | | Free text for the reader: each note is drawn on the panel's canvas, where its place is kept in the layout. The engine never reads it. |
| `meta` | key → data | | Data for the tools that start this machine, one key each (a tool reads its own key). The engine never reads it. |
| `group` | string | | Its folder in the panel's machine list, nested by `/` (`Reviews/nightly`). Empty: the folder of where it comes from ("My machines" for the first writable root, where new machines go, else the plugin that ships it). |
| `python` | path | | Companion module, relative to this file (`\` reads as `/`; not an absolute path). |
| `imports` | alias → ref | | Submachines: `./file.yaml` (relative; `\` reads as `/`, not an absolute path) or a machine id. |
| `implements` | ref | | The interface this machine implements: another machine (a relative path, a machine id, `<id>.<name>` for a machine inside a file, an import alias). The validator checks the fit (SG008): every parameter of the interface with the same type, no required parameter the interface lacks, and each non-failed root final's output -- as far as its literals show -- accepted by the interface's `output_schema`. Nothing is copied: the machine has its own states. |
| `output_schema` | JSON schema | | What a non-failed root final returns: the rendered output is validated as the machine ends; one that does not fit fails the machine with `schema_invalid`, naming the first failing path (a caller sees `submachine_failed`). For an interface, the contract of every machine that implements it. One that is not a valid JSON schema is SG001. |
| `machines` | name → machine | | Machines inside this file (keys of a machine without `stategraph`, `id`, `python`, `imports`, `group`, `machines`, `agent`, `notes`, `meta`): `do: {machine: <name>}` runs one; they share the companion module and the imports, and run no other machine of the file. |
| `params` | name → field | | The machine's parameters (run input, or a submachine's `params:`). |
| `events` | name → `{description, data}` | | The named events this machine accepts (§7). |
| `context` | name → JSON | | The machine's variables (`ctx`) with their initial values. Plain JSON, not templates. |
| `vars` | name → template, or one template | | Agent template vars for every agent this machine spawns (§11). |
| `vars_from` | agent name | | Take that agent's configured `template_vars` as vars (§11). |
| `limits` | `{max_steps, timeout, concurrency, max_cost, max_output_tokens}` | | `max_steps` (default 1000) per frame; `timeout` of the whole run, root machine only (§10); `concurrency`: leaf activities (every kind but the composites) of the whole run at once (branches, items and submachines included; a call's `sg.tool()` within its turn), root machine only; `max_cost`: USD the whole run may spend, root machine only (§10); `max_output_tokens`: the LLM output tokens (thinking included) the whole run may produce, root machine only, the same way. |
| `resources` | name → `{open, fork, close}` | | External state of each frame of this machine: a store namespace, a forum group (§14). |
| `agent` | `{name, description, input, task_param, on_wait, params, promote, visibility, category}` | | Offers this machine as an agent without a config entry: every process declares it as it starts (the keys of a `type: stategraph_machine` entry, see its README; `{}` takes the defaults: `<id>_agent`, text for one string param else json, `ask`, `private` -- a SAM offers it only with `visibility: tool` or `both`; `category`: the group the agent picker lists it under, none: Other -- its runs' sessions carry it too, and the session list's folders file them by it). A problem of the block is SG111, a warning -- the machine itself runs; a changed block counts from the next start. |
| `finally` | activity | | Runs once when a frame of this machine ends, however it ends (§14). |
| `resume` | `manual` \| `auto` | | `auto`: the API resumes an interrupted run of this machine by itself, once its owner's lease is gone -- not a run its caller handed `live` objects (only the caller can hand them again). Default `manual`: only a caller (its run key) or an operator resumes it. The root machine's counts. |
| `initial` | state name | yes | The first state: a top-level state, a choice or a junction. |
| `states` | name → state | yes | The top-level region (§3). |

**Names** -- ids, states, params, context keys, aliases, events, parallel branches,
question names, resources -- match `[a-z][a-z0-9_]*`. `finally` and `resources` are not state names. `done`, `error` and `completion` are
reserved and cannot name an event, parameter or context key.

### params

```yaml
params:
  topic:     {type: string, required: true, description: What to write about}
  max_rounds: {type: integer, default: 3}
  tone:      {type: string, enum: [formal, casual], default: casual}
  options:   {type: object, default: {}}
```

Field keys: `type` (`string`, `integer`, `number`, `boolean`, `object`, `array`,
`any` = default, `machine`, `llm_profile`), `required`, `default`, `enum`, `description`, `implements`. A `machine`
parameter holds a machine id and names the interface it must implement (`implements`, required
for it): the value is checked when the frame starts -- the machine exists, may run here,
validates and implements the interface -- before any state runs (`params_invalid`, naming
the parameter); `null` and `""` are no machine. An `llm_profile` parameter holds the name of an
LLM profile, any the running configuration has: checked as the run starts (a submachine's as that
one starts); `null` and `""` choose none, each agent then runs on its tier. A required
parameter without a default must be given. A wrong type, a value outside `enum`, a
missing required or an unknown parameter is `params_invalid`: the run does not start
(or, for a submachine, its calling state fails). `true` is not an `integer`. Code
reads them with `params.topic`; they are read-only.

### context

```yaml
context:
  draft: null
  round: 0
  issues: []
  scores: {}
```

`ctx` starts as a deep copy of this mapping in every frame (every run, every
submachine instance). Declare every field you read: reading one that is neither
declared nor assigned anywhere is warning SG105.

---

## 3. States

State names are unique within a machine file, nested states included, so a target is
always a plain name.

| Key | Applies to | Meaning |
|---|---|---|
| `type` | all | `state` (default), `choice`, `junction`, `final` |
| `description` | all | Free text for the editor |
| `entry` / `exit` | state | Python statements run on entering / leaving |
| `do` | simple state | The activity (§5); its end is the state's completion |
| `finally` | simple and composite state | An activity that runs once on every exit of the state, however it is left (§14) |
| `states` + `initial` | composite | A nested region; `initial` names a direct child |
| `transitions` | state, choice, junction | Ordered list (§4) |
| `max_visits` | state | The (n+1)-th entry within one activation of the parent region raises `loop_limit` in this state; a number or a `{{ }}` expression over params (§10) |
| `timeout` | wait state | A duration; when it expires, `wait_timeout` is raised in the waiting state |
| `after` | timer state | A duration: a state without `do` completes this long after entry (it needs a completion transition); an event it takes may come first. Not with `timeout` |
| `status` | final of the root region | `succeeded` (default) or `failed` |
| `output` | final | A template value (§6): the machine's result, or `out` of its composite |

### Simple states: completing or waiting

A state without nested states is one of two kinds.

- It **completes** when its `do` finishes -- or right after entry if it has no `do`
  but has a completion transition. The completion must select a transition; if none
  is enabled, `no_transition` is raised in that state. Silent idling is impossible.
- It is a **wait state** if it has no `do` and no completion transition. It waits for
  declared named events (§7). A wait state that accepts no event is an error (SG003).

```yaml
states:
  prepare:                       # completes right after entry: an action-only state
    entry: ctx.attempt = 0
    transitions:
      - target: work
  work:                          # completes when the agent answers
    do: {agent: stategraph_example_agent, task: "Say hello."}
    transitions:
      - target: wait_for_ok
        effect: ctx.greeting = out
  wait_for_ok:                   # a wait state: no do, no completion transition
    timeout: 1h
    transitions:
      - trigger: ok
        target: done
      - trigger: error
        guard: error.type == "wait_timeout"
        target: done
  done:
    type: final
```

(`ok` must be declared under `events:`.)

### Composite states

A composite groups states: one nested region with its own `initial`. It has no `do`.
It **completes when one of its direct `final` children is entered**; that final's
`output` becomes `out` for the composite's completion transitions. An `error`
transition on the composite handles errors of every state inside it; an event
transition on it is offered while any state inside waits.

```yaml
  review:
    initial: critique
    states:
      critique:
        do: {agent: stategraph_example_agent, task: "Critique: {{ ctx.draft }}"}
        transitions:
          - target: reviewed
            effect: ctx.notes = out
      reviewed:
        type: final
        output: {notes: "{{ ctx.notes }}"}
    transitions:
      - target: publish                  # the composite's completion: out = {notes: ...}
        effect: ctx.review = out
      - trigger: error                   # any error inside review lands here
        target: failed
```

Entering a composite resets the visit counts of all its descendants, and continues
into its `initial`. A nested final never ends the machine; only a final of the root
region does.

### Final states

A final has only `type`, `status`, `output` and `description`: no `do`, `entry`,
`exit`, `transitions`, `max_visits`. `status` belongs only to finals of the root
region. The root final's `output` is the run's output -- or, for a submachine, `out`
of the state that called it. A root final with `status: failed` fails the machine
(for a submachine: the caller gets `submachine_failed`, §8).

```yaml
  done:
    type: final
    output: {summary: "{{ ctx.summary }}", rounds: "{{ ctx.round }}"}
  gave_up:
    type: final
    status: failed
    output: {reason: "not good enough after {{ ctx.round }} rounds"}
```

`output` sees `ctx`, `params`, `run` and the companion functions -- not `out` or
`error`. Store what the output needs in `ctx` on the way there.

### Choice and junction

Pseudostates: they are passed through within one transition, never stay active.

- Their transitions have **no trigger** and **need a target**.
- A **choice** evaluates its guards **after** the incoming transition's effect, so
  they see the updated `ctx`. It must end with `guard: else`.
- A **junction** evaluates its guards **together with** the incoming transition's
  guard, before anything runs. If no branch holds, the incoming transition is not
  enabled and selection moves on to the next candidate.
- `initial` may name a choice or junction (an initial router).
- A cycle made only of pseudostates is an error.

```yaml
initial: route
states:
  route:
    type: choice
    transitions:
      - target: short_path
        guard: len(params.text) < 2000
      - target: long_path
        guard: else
```

---

## 4. Transitions

```yaml
transitions:
  - trigger: done              # default; or "error", or a declared event name
    guard: out["value"] > 0.5  # Python expression, or "else"; optional
    effect: ctx.score = out["value"]   # Python statements; optional
    target: next_state         # required, except for internal event transitions
    description: why           # optional
```

- `trigger` defaults to `done`: the **completion** of the state (its activity ended,
  or it has no `do`, or -- on a composite -- a direct final child was entered).
  `error` catches errors (§8). Any other trigger must be declared under `events:`.
- `guard: else` always holds. It must be the last transition of its trigger within
  the state; a transition after an unguarded one of the same trigger never fires
  (SG104). A blank guard (`guard: ""`, only spaces) is no guard.
- A transition **without `target`** is an **internal transition**: its effect runs,
  no state is exited or entered. It needs a named-event trigger. Completion and error
  transitions always need a target.
- `effect` holds Python statements; several lines with `|`:

  ```yaml
      effect: |
        ctx.round += 1
        ctx.history.append(out)
  ```

### Selection

- **Completion is local.** Only the completing state's own `done` transitions are
  candidates. A nested state's completion never selects an enclosing composite's
  completion transition; a composite completes only through a direct final child.
- **Errors and named events go inner-first**: the active leaf's transitions first,
  then each enclosing composite's, each in list order.
- The first transition whose trigger matches and whose guard holds fires.

### Execution

1. The source leaf and its ancestors are exited from the inside out, up to (not
   including) the innermost state that contains both source and target (the
   *domain*; the machine itself if none). Their `exit` actions run in that order.
2. The transition's `effect` runs.
3. States are entered from just below the domain down to the target; their `entry`
   actions run in that order. Entering a composite continues into its `initial`.

Transitions are external: a self-transition exits and re-enters its state (entry,
activity and `max_visits` count again). A transition from a composite to one of its
own descendants exits and re-enters the composite.

A transition through junctions or choices runs **segment by segment**: each segment exits
up to the domain of its own source and target and runs its effect; the entries come last.
So a junction outside a composite exits that composite and re-enters it, even when the
source and the final target both lie inside it: its `exit` and `entry` run again and the
visit counts inside it reset. (UML takes the domain of the whole transition here; the
validator and the engine both follow the segments.) Keep a junction inside the composite
whose states it connects.

A transition is **atomic**. If an exit action, the effect, a choice guard or an entry
action raises, `ctx`, the active states and the visit counts are restored to where
they were, and `action_failed` (or `guard_failed`) is raised in the source leaf. A
guard that raises is `guard_failed`.

---

## 5. Activities (`do:`)

A `do` mapping has exactly one **kind key**; the other keys belong to that kind or are
common keys. The kinds are a registry -- `stategraph_catalog` lists all of them with
their fields, including kinds other plugins add.

### Common keys

| Key | Meaning |
|---|---|
| `retry` | `attempts`: total tries (default 1, at most 20). `backoff`: a duration, or `{initial, factor, max}` (defaults 1, 2, 60). `errors`: the error types to retry (unknown names get SG110). |
| `timeout` | Deadline of **one attempt**. On expiry the attempt is cancelled and `timeout` is raised. Agents have no timeout by default. |
| `idempotent` | Whether a resumed run may start the activity again if it was in flight at a crash. Default `true`, for `tool` `false` (§8, `interrupted`). |
| `description` | Free text. |

Without `errors`, every error type is retried except `cancelled`, `interrupted`,
`timeout`, `template_failed`, `params_invalid`, `not_serialisable`, `unmocked`,
`no_backend`, `config`, `tool_denied` and `machine_rejected`. A timeout is retried only if `errors` lists it.
The engine is the only retry layer.

A retry of a composite (`machine`, `parallel`, `map`) runs its children again, so two more
rules apply:

- Once an activity inside the composite raised `interrupted`, the composite is not retried --
  handled or not. That activity is not idempotent; a retry would start it a second time. A
  `finally` or `close` inside does not count: the retry's frame runs its own.
- A type from the list above in the error's chain of **unhandled** causes (`error.cause`, its
  `cause`, ...) stops the composite's retry too, unless `errors` names it.
  `errors: [submachine_failed, timeout]` retries a submachine that ended because a child
  timed out; `errors: [submachine_failed]` alone does not. If the submachine handles the
  timeout itself and then fails, its own failure is the cause, and the default rule applies.

```yaml
    do:
      agent: research_worker
      task: "Find three sources on {{ params.topic }}."
      timeout: 15m
      retry: {attempts: 3, backoff: {initial: 10s, factor: 2, max: 2m}, errors: [agent_failed, timeout]}
```

Durations: a number of seconds, or a string `500ms`, `30s`, `10m`, `2h`.

### agent

Runs an agent -- a new instance, or a follow-up of an existing one -- and waits for its
answer. Any configured agent: the backend runs the registered agent itself, on an
instance session of its own; there is no list of spawnable agents to add it to.

| Key | Meaning |
|---|---|
| `agent` | Agent name. A literal, or `"{{ params.x }}"` where parameter `x` has an `enum` (every value is checked). Required, also with `continue`. |
| `task` | The message (template). Required. |
| `schema` | JSON schema: the answer is parsed as JSON and validated. One that is not a valid JSON schema is SG005. |
| `parse` | A companion function name (or `package.module:function`), called as `fn(text)`; its return value is `out`. Raising `ValueError` sends the message back to the same instance as feedback. |
| `parse_retries` | Feedback rounds for `schema`/`parse`/`check` failures (default 1, at most 5). |
| `check` | A companion function (or `module:func`), `fn(out)` or `fn(sg, out)`, sync or async, run on the usable answer: raising `ValueError` sends its message back to the same instance as feedback (`parse_retries` rounds), then raises `check_failed`. Without `schema`/`parse` it sees the answer text. Its `sg.tool()` calls are keyed by the answer they check: a resume whose agent answers anew calls them anew. |
| `vars` | Template vars for this call (templates), over the machine's (§11). |
| `llm_profile` | The LLM profile this call runs on instead of the agent's own, as `--llm` does; the agent's chain stays its fallback. A literal, or `"{{ params.x }}"` with an `enum` -- every value must be a configured profile (SG007) -- or of `type: llm_profile`: any profile the configuration has as the run starts, or empty for no choice. Not together with `advanced`; with `model_tier` only from a parameter: the tier holds where it is empty. |
| `llm_params` | LLM params for this call -- `service_tier`, `thinking_level`, `max_tokens` ... -- over the agent's own for the model it runs on (`llm_profile`, or its advanced one with `advanced`), in the feedback rounds too; a fallback model the agent switches to after an error, and its advanced model when it escalates a stuck run, run with the agent's own params. A map of templates, or one template that renders to an object. Only `service_tier`, `thinking_level`, `thinking_budget`, `include_thoughts`, `max_tokens`, `temperature`, `provider_affinity_minutes`: which model and where the request goes stay the agent's (SG005, or `config` for one template). Example: `llm_params: {service_tier: "{{ params.service_tier }}"}`. |
| `tool_bindings` | `{tool pattern: {parameter: value}}` the call's tool calls are held to -- in its feedback rounds too, and kept with the instance: a later `continue` that names none runs bound, one naming others fails (`config`); and in every sub-agent it spawns through a SAM, which can hold it tighter but never looser. Patterns as in the allowlist; the values are templates, rendered per call, a value that renders to no string, number or boolean fails the step (`config`) before the agent runs. Example: `tool_bindings: {"store/*": {namespace: "{{ ctx.store }}"}}`. |
| `tools` | Tool patterns this call is narrowed to (as the allowlist's: `server/*`, `server/server_tool`, a bare tool name), or one template that renders to a list. A tool call none of them matches is refused; it never grants more than the allowlist; `[]` allows no tool. Kept with the instance: a `continue` stays narrowed and may narrow further with its own `tools`. A literal pattern no tool of the agent can match is an SG007 warning. The rendered list is journaled with the call. Sub-agents it spawns run with their own allowlist. |
| `skills` | Skills added to this call's instance as if configured `always`: `<plugin>/<skill>` or a skill's name, a list or one template. An unknown one fails the call (`config`), naming it. Kept for the instance's `continue`s; another call without them does not have them. `tool_bindings`, `tools` and `skills` on an agent name that is a machine (its facade) fail the call with `config`: its steps run agents of their own. |
| `model_tier` | `worker`, `normal` or `advanced`: the model tier this call runs on instead of the agent's own `model_tier`, in its feedback rounds too. A later `continue` names its own. |
| `advanced` | `true` uses the agent's advanced model profile: the same as `model_tier: advanced`. |
| `continue` | Template: an instance id (of this run, and of the agent `agent` names) to follow up instead of starting a new instance. The instance keeps its conversation, also across a resume. One call per instance at a time: a second concurrent `continue` of it fails with `config`. |

`out` is the answer text, or the parsed value when `schema` or `parse` is set (with
both, `parse` runs first and its result is validated against `schema`). After the
feedback rounds, a still unusable answer raises `parse_failed` (with `parse`) or
`schema_invalid`. `activity.instance_id` names the instance, for a later `continue`.

```yaml
  rate:
    do:
      agent: stategraph_example_agent
      task: |
        Rate this text from 1 to 5 and name its biggest problem.
        Answer with JSON only: {"score": <1-5>, "problem": "<one sentence>"}

        {{ ctx.text }}
      schema:
        type: object
        required: [score, problem]
        properties:
          score: {type: integer, minimum: 1, maximum: 5}
          problem: {type: string}
    transitions:
      - target: done
        guard: out["score"] >= 4
      - target: improve
        guard: else
        effect: |
          ctx.problem = out["problem"]
          ctx.rater = activity.instance_id
```

A parser in the companion module:

```python
def parse_verdict(text):
    """'VERDICT: yes|no' on the last such line -> bool; anything else goes back as feedback."""
    for line in reversed(text.splitlines()):
        if line.strip().upper().startswith("VERDICT:"):
            value = line.split(":", 1)[1].strip().lower()
            if value in ("yes", "no"):
                return value == "yes"
    raise ValueError("end your answer with one line 'VERDICT: yes' or 'VERDICT: no'")
```

```yaml
    do:
      agent: stategraph_example_agent
      task: "Is the plan below complete? Explain briefly, then end with VERDICT: yes or VERDICT: no.\n\n{{ ctx.plan }}"
      parse: parse_verdict
      parse_retries: 2
```

Following up the same instance:

```yaml
  shorten:
    do:
      agent: stategraph_example_agent
      continue: "{{ ctx.rater }}"
      task: "Now rewrite the text so that its biggest problem is gone. Answer with the text only."
```

### tool

Calls a tool directly, without an LLM, through the runner agent of the machine's folder
(`stategraph_catalog` with `machine_id` names it and its tools). Only tools in that
runner's allowlist can be called, and never stategraph's own tools.

| Key | Meaning |
|---|---|
| `tool` | The flat tool name as agents see it, **with its instance prefix** (`stategraph_json_manage_json`). A literal, or `"{{ params.x }}"` with an `enum`. |
| `args` | Arguments (a template map). |
| `error_if` | Python expression over `out`; true turns the result into `tool_failed`. |

`out` is the tool's result. An error-shaped result (`{"status": "error", ...}` and
the other shapes the core recognises) or a true `error_if` raises `tool_failed` with
`error.data` = the whole result. A tool the runner may not call raises `tool_denied`.
Configured secrets (`inject_params` of the plugin) are added after rendering, so they
never appear in a machine file. A tool activity is not idempotent by default.

```yaml
  save:
    do:
      tool: stategraph_json_manage_json
      args:
        operation: write
        doc: result
        if_exists: replace
        data: "{{ {'summary': ctx.summary, 'rounds': ctx.round} }}"
    transitions:
      - target: done
      - trigger: error
        guard: error.type == "tool_failed"
        target: report_problem
        effect: ctx.problem = error.message
```

### decide

Asks a decision model -- one call, no prose -- or, with `by:`, an agent. Which model
decides is configuration, never part of the machine: `llm_system.default_decision_profile`,
or a `profile` of `llm_system.decision_profiles` (`stategraph_catalog` lists them).

| Key | Meaning |
|---|---|
| `decide` | `noul` (probability of yes), `choice` (one option), `score` (a point on a scale), or `questions` (several named questions in one call) |
| `question` | What to decide (template). Required for noul/choice/score. |
| `criteria` | choice: `{option: meaning}` with ≥ 2 options; score: `[lowest, …, highest]` with ≥ 2 entries; noul: optional `{"true": …, "false": …}` (quote the keys: unquoted, YAML reads them as booleans) |
| `input` | The content to judge (template, text or object). Required and not empty (empty: `template_failed`). |
| `questions` | For `decide: questions`: `{name: {type, question, criteria}}` |
| `profile` | Decision profile (`llm_system.decision_profiles`); default: the configured default. |
| `by` | An agent that decides instead of a decision model: a literal, or `{{ params.x }}` with an enum -- checked like an `agent:` (SG005/SG007). Not together with `profile`. |
| `model_tier` | With `by`: `worker`, `normal` or `advanced`, the model tier the agent runs on instead of its own. |
| `advanced` | With `by`: `true` uses the agent's advanced model profile: the same as `model_tier: advanced`. |
| `parse_retries` | With `by`: feedback rounds when its answer is not usable (default 1, at most 5). |

`out` is `{value, confidence, probabilities}`; `confidence` and `probabilities` may be
`null`. `value` is a probability 0–1 (noul), the option name (choice), or a position
on the scale counted from 0 (score; it may fall between points, e.g. `2.96`). For
`decide: questions`, `out` is `{name: {value, confidence, probabilities}}`.

With `by:` the agent gets every question with the form of its answer (a probability, one of
the options, one of the levels) and the content, and answers in JSON; an answer outside the
form goes back to the same instance as feedback, and after `parse_retries` rounds raises
`schema_invalid`. The questions reach it as JSON, as a decision model gets them: a choice
option is a string (`2` becomes `"2"`). It runs on an instance of its own with the machine's vars, like an agent
activity. `out` has the same shape: `value` as above (a score is the position of the level it
names, a whole number), `confidence` and `probabilities` are `null`. `activity.instance_id` is
the agent's instance. Criteria that a template renders into the wrong shape raise
`template_failed` before the agent is asked. A mock is the same `out` either way.

```yaml
  ending:
    do:
      decide: choice
      by: stategraph_example_agent                     # an agent judges instead of a decision model
      question: Which ending fits this story?
      criteria: {open: leaves the question open, closed: resolves it, twist: turns it around}
      input: "{{ ctx.record }}"
```

```yaml
  ready:
    do:
      decide: noul
      question: Is this chapter ready for a reader without further revision?
      criteria: {"true": "polished, consistent, complete", "false": "needs another pass"}
      input: "{{ {'chapter': ctx.chapter, 'notes': ctx.notes} }}"
    transitions:
      - target: publish
        guard: out["value"] >= 0.7
      - target: revise
        guard: else

  route_ticket:
    do:
      decide: choice
      question: Which team should handle this ticket?
      criteria:
        billing: payments, invoices, refunds
        tech: bugs, errors, outages
        sales: prices, upgrades, new customers
      input: "{{ params.ticket }}"
    transitions:
      - target: billing
        guard: out["value"] == "billing"
      - target: tech
        guard: out["value"] == "tech"
      - target: sales
        guard: else

  clarity:
    do:
      decide: score
      question: How clear is this explanation for a beginner?
      criteria: [unusable, confusing, acceptable, clear, excellent]
      input: "{{ ctx.explanation }}"
    transitions:
      - target: done
        guard: out["value"] >= 3          # "clear" or better
      - target: rewrite
        guard: else

  tags:
    do:
      decide: questions
      input: "{{ ctx.summary }}"
      questions:
        pricing: {type: noul, question: Is pricing a main topic of this text?}
        audience:
          type: choice
          question: Who is the main audience?
          criteria: {beginners: new to the field, practitioners: use it daily, experts: build it}
    transitions:
      - target: done
        effect: |
          ctx.pricing = out["pricing"]["value"] >= 0.5
          ctx.audience = out["audience"]["value"]
```

### call

Calls a Python function: a companion function by name, or `package.module:function`.
A first parameter named `sg` receives the read-only scope, `sg.tool()` for journaled tool
calls and `sg.Error` (§14).

| Key | Meaning |
|---|---|
| `call` | `build_index` (companion) or `package.module:function` |
| `args` | Keyword arguments (a template map) |

The function is called as `fn(**args)`, or `fn(sg, **args)` if its first parameter is
named `sg` -- it then receives the read-only scope (`sg.ctx`, `sg.params`, `sg.run`).
It may be sync or async. `out` is its return value, normalised to JSON. An exception
raises `call_failed`.

A sync function runs in a worker thread (the plugin's own pool of 8), so terminate and
`timeout` take effect while it works. A hung call holds its thread; once all 8 are held, the
next sync call waits, and the wait counts against its `timeout`. A thread cannot be killed: on a timeout or terminate the activity ends at once and the
thread's late result is dropped, but the thread runs on to its end -- unless the function checks `sg.cancelled`, a
`threading.Event` set once nobody waits for its answer (`if sg.cancelled.wait(1.0): return` instead of
`time.sleep(1.0)`). `sg.tool()` works only on
the run's event loop: make a function that calls tools `async` (a sync one may only
`return sg.tool(...)`, which is then awaited).

`sg.live` is a read-only mapping of the objects a Python caller handed the run
(`service.run_to_end(..., live={...})` or `start_run(live=...)`: a pipeline instance, a
client) -- never journaled, only their names (trace `live_objects`). It is empty in a run
started without them, and after a resume from the panel or by another process: a function
that needs one fails there (`call_failed`) unless it checks (`sg.live.get("pipeline")`).

A `call` activity is the place for deterministic computation that is too big for an
effect, and for reading the outside world (a file, a database row): its result is
journaled, so a resumed run gets the same value without calling again. Unlike code
fields, a `call` activity may do I/O. It runs for real even in a mock-only run.

```python
# companion module
def check_plan(chapters, min_words):
    short = [c["title"] for c in chapters if c.get("words", 0) < min_words]
    return {"ok": not short, "short": short}
```

```yaml
  check:
    do:
      call: check_plan
      args: {chapters: "{{ ctx.plan['chapters'] }}", min_words: 800}
    transitions:
      - target: done
        guard: out["ok"]
      - target: fix_plan
        guard: else
        effect: ctx.short = out["short"]
```

### callback

A URL that sends one event to this run, once, until it expires: for a system outside (a mail, a webhook)
to answer a wait. `out` = `{url, event, expires}`; `POST` to the URL sends the event (a JSON body
`{"data": ...}` is its data, at most 64 KB), `GET` shows what it would send. A used or expired URL, and
one of a run that ended, answers 404; data that does not fit leaves it usable. The URL is a bearer key:
whoever holds it sends the event once -- it lies in the out, so in the journal, ctx and wherever the
machine passes it (the server's logs mask its token). A system outside reaches it only once the operator
opens `/plugins/<instance>/callback*` in `auth.endpoint_security` and `auth.plugin_security` (it lies
under the plugin's admin rule) and, with `network.remote_paths` set, lists `/plugins/<instance>/callback`
there (README, Security).

| Key | Meaning |
|---|---|
| `callback` | The event (a literal this machine declares) |
| `frame` | The frame it goes to (template); default: the one that takes it |
| `expires` | How long it holds (default `168h`, at most `720h`) |

### acquire, release

A slot of a semaphore that every run of the stategraph instance shares -- N render servers, one coder
worktree. The instance's config names them: `semaphores: {producers: 4}`; a reload changes a capacity at
once (each try reads it). `acquire: producers` takes the lowest free slot; `out` is its index (0 up to
capacity - 1), so the machine can pick the server by it. While every slot is held the run waits: status
`waiting`, `view.slot_waits` names the semaphore, the wait is no running time (`limits.timeout` does not
count it) and takes no `limits.concurrency` turn. A pause takes effect in the wait (hook `wait`; `set` is
refused there -- step to the state's exit first); a `timeout` on the acquire bounds its wait (error
`timeout`). `release: producers` gives this frame's slot back
(`out`: its index, or `null`). The frame that acquired holds the slot until then, or until it ends -- done,
failed, cancelled: a slot never outlives its holder. An activity pair, not a state key: a slot usually
spans several states (take a server, render, upload), and the frame bound releases it on every way out,
as `resources` close. A frame holds one slot of a semaphore: an acquire it reaches again while it holds
one (a retry edge back to the acquire state) gets that same slot at once, and parallel branches of one
frame share it. To hold a slot per item of a fan-out, acquire it in the item's submachine.

An interrupted holder keeps its slot for the instance's `semaphore_hold_seconds` (default 300): a restart
resumes it within that time and it goes on. After it the slot is free; when the holder is resumed later it
waits until the run that took the slot gives it back -- its replayed steps chose by that index -- and a
`lifecycle` row `slots` names what it holds again. A fork past an acquire waits for that slot the same
way. A run resumed only to end (a terminate) waits for no slot: its end releases them anyway. A
mock-only run takes no real slot: it needs a mock for each acquire (the mock is the slot index). A name the instance does not configure is an SG007 warning, and the run fails there with `config`.

`key` (a template, rendered when the acquire runs) splits a semaphore: the capacity counts per key, so
`semaphores: {ticket: 1}` with `do: {acquire: ticket, key: "{{ params.ticket }}"}` lets one run per ticket
work and makes a second run of the same ticket wait, while other tickets go on. `view.slot_waits` and the
`slots` row name the key (`sem_key`); a frame holds one slot per semaphore and key. `release: ticket` gives
back every key's slot the frame holds, `release: ticket, key: ...` only that key's. A key that renders to
nothing (null, an empty string, an object) fails the acquire with `template_failed`.

```yaml
render:
  do: {acquire: producers}
  transitions: [{target: work, effect: ctx.server = out}]
work:
  do: {call: render_on, args: {server: "{{ ctx.server }}"}}
  transitions: [{target: give_back}]
give_back:
  do: {release: producers}
  transitions: [{target: publish}]
```

| Key | Meaning |
|---|---|
| `acquire` / `release` | The semaphore: a name in the instance's `semaphores` (a literal) |
| `key` | Template: the capacity counts per key (one run per ticket); on `release` only that key's slot |

### emit

Tells how far the run is: a status line its caller sees (a machine agent's caller, the chat; the first
500 characters) and a message in the run's session. `out` is the text. Journaled: a replay does not tell
it again; it runs in a mock-only run too.

| Key | Meaning |
|---|---|
| `emit` | The text (template), e.g. `"chapter {{ ctx.n }} of {{ params.chapters }} drafted"` |

### machine

Runs an imported machine as a submachine, in its own frame (§12) -- or one chosen at run time.

| Key | Meaning |
|---|---|
| `machine` | An import alias, or a template that renders to a machine id |
| `implements` | The interface (a ref as in `imports`): required with a template; with an alias, the import must implement it (SG008) |
| `params` | Its parameters (a template map) |

`out` is the `output` of the final it ends in. A final with `status: failed` raises
`submachine_failed` with `error.data` = that output; an unhandled error inside raises
`submachine_failed` with `error.cause` = the inner error.

A machine chosen at run time: `do: {machine: "{{ expr }}", implements: <ref>, params: …}`. `implements` is required then; the params are checked against the interface (SG006). At run time the template renders to a machine id (`<id>` or `<id>.<name>`), and the machine must exist, be one the run's runner may run (the rule for imports), validate without errors and implement the interface (be it, or declare `implements` naming it) -- else `machine_rejected`, with `error.data` = `{machine, reason}`. `null` or `""` runs nothing: `out` is `null` and the journal records the empty slot (`activity.machine` = `null`). The journal and the frame name the chosen id. The run records the machine's definition (with its imports) when it first starts it; a resume, a replay and a fork run that recorded definition, whatever the store holds by then. A parameter `{type: machine, implements: <ref>}` holds such an id: it is checked the same way when the frame starts, before any state runs (`params_invalid`, naming the parameter); `null` and `""` are no machine.

```yaml
imports:
  critique_round: ./critique_round.yaml
states:
  review:
    do:
      machine: critique_round
      params: {text: "{{ ctx.draft }}", strict: true}
    transitions:
      - target: judge
        effect: ctx.notes = out["notes"]
      - trigger: error
        guard: error.type == "submachine_failed"
        target: failed
```

### parallel

Runs several activities at once and joins when all are done.

| Key | Meaning |
|---|---|
| `parallel` | `{branch: activity}` (≥ 1 branch; names like state names) |
| `fail` | `fast` (default): the first failure cancels the other branches and is raised, with `error.branch`. `collect`: all branches run to the end; nothing is raised. |
| `join` | `all` (default): every branch. `first`: the first branch that succeeds ends the parallel, the others are cancelled (their finally runs); `out` = `{that branch: out}`. `{count: n}`: the first n that succeed. A failed branch only counts against the ones still to succeed; once too many failed, `join_failed` is raised with `error.data` = `{branch: error}`. Not with `fail`. A resume takes the branches the recorded run took. |

`out` is `{branch: out}`. With `fail: collect`, `out[branch]` is
`{"status": "succeeded", "out": …}` or `{"status": "failed", "error": {…}}`.

```yaml
  opinions:
    do:
      parallel:
        style: {agent: stategraph_example_agent, task: "Judge the style only:\n\n{{ ctx.text }}"}
        facts: {agent: research_worker, task: "Check the facts only:\n\n{{ ctx.text }}"}
      fail: collect
    transitions:
      - target: merge
        effect: |
          ctx.opinions = {name: r["out"] for name, r in out.items() if r["status"] == "succeeded"}
```

A branch may be any activity: a `machine` (a submachine per branch), a `map`, another
`parallel`. Each agent instance has its own session, so parallel agent activities may
set different `vars` (§11).

### map

Runs one activity per item of a list.

| Key | Meaning |
|---|---|
| `map` | A Python expression giving the list (a code field: no braces). A tuple or a generator counts as one; `None` is no items; anything else -- a string, a dict (write `list(d.items())`), a number -- fails `template_failed`. A dict, set or text the expression itself shows (`{...}`, `'...'`, an f-string) is SG005 |
| `each` | The activity per item |
| `as` | Name of the item variable (default `item`) |
| `concurrency` | Items at once (default 1 = strictly one after another in list order; at most 64) |
| `fail` | As in `parallel`; a fast failure carries `error.index` |
| `until` | Python expression over `out` (and the item, `index`): the first item in list order it holds for ends the map; `out` = the results up to it, later items are cancelled or never start. By index, not by time: with `concurrency` > 1 an earlier item still finishes first. |

`out` is a list in item order (`[]` for no items), whatever order the items finish
in. Inside `each`, the item variable and `index` (0-based) are in scope.

`error.branch` and `error.index` always name the failed child of the state's own join: a
`map` or `parallel` nested in that child set them first, and each join on the way out
overwrites its key with its own child and drops the other one.

```yaml
  translate:
    do:
      map: ctx.paragraphs
      as: paragraph
      concurrency: 4
      each:
        agent: stategraph_example_agent
        task: "Translate paragraph {{ index + 1 }} into German. Answer with the translation only.\n\n{{ paragraph }}"
    transitions:
      - target: done
        effect: ctx.translated = out
```

For a loop that must see the previous item's result, use `concurrency: 1` with a
submachine per item and carry the state in the item, or loop with states and a
counter in `ctx` (see `patterns.md`).

---

## 6. Python and templates

### Code fields -- plain Python, no braces

`guard` (expression, or `else`), `effect`, `entry`, `exit` (statements), `map`,
`until` and `error_if` (expressions). Writing `{{ }}` around code is error SG004.
`match` statements work; their capture names are names like any other.

YAML reads `: ` and ` #` inside a plain value as structure and comment. Code that
contains them -- a dict literal, a string with a colon -- goes into a block scalar:

```yaml
    effect: |
      ctx.problem = error.state + ": " + error.message
      ctx.summary = {"state": error.state, "type": error.type}
```

### Template fields

Exactly these: `task`, `args`, `params`, `vars`, `llm_params`, the values of `tool_bindings`, an agent's `tools` and `skills` (one template for the list), a `machine` bound to an interface, `question`, `questions`,
`criteria`, `input`, `continue`, `emit`, a callback's `frame`, a final's `output`, and
the kind value (`agent`, `tool`, `by`, `llm_profile`) of the form
`"{{ params.<name> }}"`. `max_visits`, a `timeout` and a timer's `after` may be a
`{{ }}` expression over `params` only (§10). Everything else is literal: `schema`, `retry`,
`as`, `concurrency`, `fail`, `description`, `context` values, the kind value otherwise.

A template value is literal unless it contains `{{ }}`.

- A value that is **exactly one** `{{ expr }}` keeps the expression's type:
  `data: "{{ ctx.scores }}"` passes a dict, `items: "{{ ctx.list[:3] }}"` a list.
- In **mixed text**, each expression is inserted as text: strings as they are, dicts
  and lists as JSON, `None` as empty text.
- An expression ends at the first `}}` that closes a parseable Python expression, so
  dict literals work: `"{{ {'a': ctx.x} }}"`.
- A literal `{{` is written `{{ '{{' }}`.
- In a mapping or list, every string inside is rendered.
- Quote a YAML value that starts with `{{` -- unquoted, YAML reads it as a mapping
  (SG001).

```yaml
task: "Summarise {{ params.title }} in {{ params.sentences }} sentences."   # text
args:
  doc: "{{ params.doc_id }}"                # keeps the string
  data: "{{ {'title': params.title, 'tags': ctx.tags} }}"   # a dict
  limit: 10                                 # literal
input: "{{ ctx.draft }}"
```

A value that looks like a reference but has no braces (`input: ctx.draft`) is the
literal text `ctx.draft` -- warning SG107.

### Names in scope

| Name | What | Bound in |
|---|---|---|
| `ctx` | the frame's context | everywhere |
| `params` | bound parameters, read-only | everywhere |
| `run` | `id`, `origin` (the first run of a fork chain; use it to name external things), `step` (frame-local), `state`, `visits` (visit counts by state name, frame-local), `frame`, `cost` (USD the run's activities have spent so far, §10) | everywhere |
| companion names | every public name of the companion module | everywhere |
| `out` | result of the activity that completed (plain data), or the output of the nested final that completed a composite | completion transitions, `error_if` |
| `activity` | meta of that activity: `instance_id`, `request_id`, `attempts`, `duration_s`, `mocked`, and per kind `agent`, `feedback_rounds`, `model`, `cost` -- always present, `null` when they do not apply; whether an outcome was replayed is not exposed | completion and error transitions |
| `error` | `type`, `message`, `state`, `data`, `cause` (and `branch` / `index` from parallel / map); `where` when machine code failed -- the field (`one.exit`, `one.transitions[1].effect`, `use.do.args.x`, `m.vars`), with `file`, `line` and `code` (that line's text) in the error dict | error transitions |
| `event` | `name`, `data` | event transitions |
| item variable, `index` | the map variables (name set by `as`) | inside `map.each` |
| `resources` | `resources.<name>`: what each resource's `open` (or `fork`) returned, read-only; `null` while it is not opened (its `open` failed, or has not run yet) | everywhere, in a machine that declares `resources` |
| `ending` | `reason` (`transition`, `finished`, `failed`, `cancelled`), `state`, `error` | `finally` activities and resource `close` |
| `fork_source` | the source run's value of this resource (`ctx` is the source's at the fork point) | a resource's `fork` |

`entry`, `exit`, activity templates, `map` and a final's `output` see only the
"everywhere" names. Using a name where it is not bound (`out` in an entry, `error` in
a completion transition) is SG004. Python builtins are available (`len`, `sorted`,
`min`, `any`, `str`, …).

**Access rules.** `ctx`, `params`, `run`, `error`, `event`, `activity`, `resources` and `ending` allow
attribute access at the top level (`ctx.draft`, `error.type`) and item access
(`ctx["draft"]`). Below the top level the values are plain JSON data -- dicts, lists,
strings, numbers -- so use item access: `ctx.critique["notes"]`,
`event.data["reason"]`, `error.data["error"]`, `error.cause["type"]`,
`ending.error["type"]`, `run.visits["repair"]`; an attribute there
(`error.cause.type`) is SG004. `out` is plain data itself:
`out["value"]`, `out[0]`, or `out` for a text answer.

**Writing ctx.** Only `effect`, `entry` and `exit` may change `ctx`:
`ctx.x = …`, `ctx["x"] = …`, `ctx.items.append(…)`, `ctx.count += 1`, `del ctx.x`.
Guards, templates, `map`, `error_if` and debugger expressions are read-only; a change
there raises `guard_failed` ("ctx mutated"). The other namespaces are read-only
everywhere: assigning or deleting a field of `params`, `run`, `resources`, `error`,
`event`, `activity` or `ending` (`error.message = …`) is SG004 -- unless the code has a
local variable of that name (`for event in ctx.events: ...`).

### The companion module

```yaml
python: review_loop.py
```

Every public name of the module (not starting with `_`) is in scope in all code and
templates of this machine file, and its functions can be `parse` and `call` targets.
The module is not executed to validate a machine -- its names come from a scan of what it
binds at the top level, also inside top-level `if`/`try`/`with`/`for` blocks (an import
with a fallback). The scan takes as a function a `def`, a class, a name imported with
`from … import`, and a name assigned anything but data (`build = partial(...)`, a
lambda) -- data being a literal, arithmetic or a comparison of data, or an `and`/`or` of
data (`LIMIT = -1` is data); `a, b = 1, f` pairs each name with its own value, and a name
unpacked from anything else (`a, b = make()`), or bound by a loop, a `with` or a walrus, counts as a function;
a star import's names are unknown to it, so with one it takes any name and the run decides. Companion functions used by code
fields and templates must be pure (§9). An imported machine has its own companion module;
names do not leak between files.

For a run the module is executed as a real module of its own (in `sys.modules` while the
run holds it), so dataclasses, pydantic models -- also with `from __future__ import
annotations` -- and `typing.get_type_hints` work as in any module.

---

## 7. Events

```yaml
events:
  approve:
    description: The reviewer accepts.
  reject:
    description: The reviewer sends it back.
    data: {type: object, required: [reason], properties: {reason: {type: string}}}
```

- **Declaration.** Every named trigger must be declared under `events:` (SG002).
  `data` is an optional JSON schema for the payload; one that is not a valid JSON schema
  is SG001.
- **Sending.** `stategraph_send_event(run_id, name, data?, frame?)` (or the panel)
  records the event before it returns, so it survives a restart.
- **Routing.** Without `frame`, the event goes to the frame that takes it now: one
  waiting in a wait or timer state where that state or a composite around it has a
  transition with that trigger. If several frames take it, the call is refused: name
  the frame. If none takes it now -- a state running an activity takes no events, not
  even with its own event transition -- it waits in the run's inbox (`queued: true`)
  for the first wait that accepts it: deferred, not dropped. Should the frame it went to
  end before taking it, it goes back to the inbox. With `frame`, that frame's machine
  must declare the event (else refused); an event addressed to a frame that ends before
  taking it is dropped, traced as `event_dropped`.
- **Delivery.** A frame takes events only in a wait state, in arrival order. Events
  never interrupt a running activity. Every submachine frame waits and receives
  independently -- a submachine waiting for approval inside a `parallel` branch or a
  map item works.
- **Handling.** `event.name` and `event.data` are bound in event transitions. An
  internal transition (no `target`) handles an event and keeps waiting.

```yaml
  awaiting_review:
    timeout: 48h
    transitions:
      - trigger: comment                # internal: note it, keep waiting
        effect: ctx.comments.append(event.data["text"])
      - trigger: approve
        target: publish
      - trigger: reject
        target: revise
        effect: ctx.reason = event.data["reason"]
      - trigger: error
        guard: error.type == "wait_timeout"
        target: expired
```

---

## 8. Errors

`error.type` is one of:

| Group | Types |
|---|---|
| activities | `agent_failed`, `schema_invalid`, `parse_failed`, `tool_failed`, `tool_denied`, `decision_failed`, `check_failed`, `call_failed`, `submachine_failed`, `machine_rejected`, `join_failed`, `activity_failed` (an unexpected exception in a kind from another plugin), `timeout`, `interrupted`, `template_failed`, `params_invalid`, `unmocked`, `no_backend`, `config` |
| engine | `loop_limit`, `no_transition`, `guard_failed`, `action_failed`, `wait_timeout`, `not_serialisable`, `budget_exceeded` (§10) |

- **Handling.** An error is dispatched as the `error` event of the state where it was
  raised; selection walks outward (the state, then each enclosing composite). Filter
  with a guard: `guard: error.type in ("tool_failed", "timeout")`.
- An error raised while an error transition is selected or executed ends the frame;
  it is not handled twice. That includes a `loop_limit` raised by entering the
  transition's target past its `max_visits` (`error.cause` is the error the transition
  handled). So a state entered by an error transition cannot catch its own `loop_limit`:
  bound the loop in that transition's guard, e.g. `run.visits.get("repair", 0) < 2`, and
  let the next error transition take the end (patterns §3).
- **Unhandled errors** end their frame as failed. For a submachine, the calling state
  then receives `submachine_failed` with `error.cause` = the inner error; its message
  ends with the cause, `<alias> ended in <state> (failed): <cause type>: <cause
  message>` (the cause cut at 500 characters). Only a failing root frame fails the run.
- A `CancelledError` that the run did not cause -- a library cancelled a future inside
  an agent, tool, decide or call activity -- fails the activity (`agent_failed`,
  `tool_failed`, `decision_failed`, `call_failed`), and its error transition fires. Only
  the run's own cancel (terminate, the run's `limits.timeout`, a failing fast sibling)
  ends an activity without an error.
- **Not catchable** -- these end the run: more than `limits.max_steps` dispatches in
  a frame (`step_limit`), the run timeout (`timed_out`), terminate (`cancelled`), and a
  replay divergence (`diverged`).
- `interrupted`: a non-idempotent activity (by default every `tool`) was in flight
  when the process stopped; a resume does not start it again. `error.data` holds its
  rendered inputs. Handle it where a second call would do harm, e.g. by looking up
  whether the first call took effect. A non-idempotent submachine first ends the frame it
  had started (its `finally` and `close` run); in a run being terminated it ends
  `cancelled` instead.
- `unmocked`: a mock-only run met an agent, tool or decide activity without a mock.

---

## 9. Purity and data

All code fields and templates, and every companion function they call, must be
**pure functions of the scope**: no I/O, no clock, no randomness, no environment, no
set iteration order and no `hash()`. The engine replays a run by re-running this code
against the journal, and checks it: a different result is a divergence and stops the
run. Reading the outside world is an activity (`tool`, `call`) whose result goes into
`ctx`.

SG106 warns about calls into `random`, `time`, `uuid`, `secrets`,
`datetime.now/utcnow/today`, `date.today`, `os.getenv/urandom`, and `open()`,
`input()`, `hash()`, `set()`, `frozenset()`, `id()` and set literals. Write membership
tests with tuples: `x in ("a", "b")`.

**Data is JSON.** `ctx` must hold JSON data; a value that is not (a set, an object)
raises `not_serialisable`. So does a final `output` that renders to something that is not
JSON (a dict with tuple keys): the frame fails, and its `finally` activities run. Every value that crosses a boundary -- activity results,
submachine params, map items, final outputs, event data, debugger edits -- goes
through a canonical JSON round trip: tuples become lists, dict keys become strings,
and every activity result is a fresh copy (dataclasses and pydantic models are dumped
first).

---

## 10. Counters, limits, time

- `run.step` counts the dispatches of the current frame; `run.visits["state"]` its
  entries of a state. Both are frame-local.
- `max_visits: n` on a state: the (n+1)-th entry within one activation of the parent
  region makes the state active **without** running its entry action or activity and
  raises `loop_limit` in it. Entering a composite resets the counts of everything
  inside it. SG103 warns about every loop without `max_visits` on one of its states:
  only `max_visits` silences it, a guard on a counter does not. A loop entered by an
  error transition cannot catch its own `loop_limit` (§8): bound it with a guard on
  `run.visits` and leave SG103 standing there.
- `limits.max_steps` (default 1000) bounds the dispatches of each frame of the machine
  that declares it; exceeding it ends the run (`step_limit`).
- An activity `timeout` applies per attempt.
- `max_visits`, a wait state's `timeout`, a timer's `after` and an activity's `timeout`
  may be a `{{ }}` expression over `params` instead of a literal -- `max_visits:
  "{{ params.max_rounds + 1 }}"`, `timeout: "{{ params.wait_minutes }}m"`. It is
  evaluated when the state is entered (the activity starts); params are fixed per frame,
  so a replay gets the same value. It reads `params` only (SG004 otherwise); a value that
  is no whole number >= 1 (max_visits) or no duration raises `template_failed` in the
  state -- also a `max_visits` that gives nothing (an optional param left out): it is
  refused, never unbounded. A param-driven `max_visits` bounds a loop for SG103 too.
- `limits.max_cost` (USD, root machine only) bounds the run's spend: `run.cost` is what
  the activity outcomes met so far cost (`meta.cost` -- agent, decide, and the LLM calls
  of a call), counted again as a resume or fork replays them, so a replay reads the same
  value at the same point. A submachine's own `max_cost` is ignored (SG108). Once
  `run.cost` reaches the limit, an agent, decide or call activity fails with `budget_exceeded` instead of starting -- catchable like any error,
  not retried, journaled. The activity that crossed the limit finishes, but no retry
  attempt of it starts past the limit (it fails `budget_exceeded`); `finally`
  activities and `sg.tool()` calls are not stopped. A guard can branch on it before:
  `guard: run.cost < 0.8 * 5`. `limits.max_output_tokens` works the same over
  `run.output_tokens` (`meta.tokens.completion`): the same cap on every model and route.
  Read it in the frame that runs the branches, after
  their join: inside a parallel branch or a map item it counts the siblings that
  finished first, and a replay may finish them in another order.
- A wait state's `timeout` starts when the wait starts; its deadline is stored, so a
  resumed run waits only the rest. An internal transition does not restart it.
- `limits.timeout` bounds the whole run, counting only time in status `running` (not
  `waiting`, `paused`, `interrupted`). It is honoured on the root machine only
  (SG108 warns when such a machine is used as a submachine).

---

## 11. Agent template vars

Agents are steered by session template vars (prompt branches, store namespaces,
shared prompt blocks). A machine sets them declaratively:

```yaml
vars:                                   # for every agent this machine spawns
  phase: "{{ params.phase }}"
  genre: thriller
vars_from: report_coordinator           # that agent's configured template_vars
states:
  write:
    do:
      agent: stategraph_example_agent
      task: "..."
      vars: {tone: "{{ ctx.tone }}"}    # only for this call
```

The effective vars of an agent activity are merged in this order, each layer over the
one before: the calling frame's effective vars (a submachine inherits its caller's),
then this machine's `vars_from` and `vars`, then the activity's own `vars`. So a
submachine's own var overrides the caller's var of the same key -- a reusable
submachine sets `phase: "{{ params.phase }}"` per call and the caller's `phase`
cannot shadow it -- and an activity's `vars` win over both. The instance's session
holds exactly these effective vars during the call, over the agent's own configured
`template_vars`: they are replaced for every agent call, never accumulated. A
follow-up (`continue`) sees the values of its own call. They are journaled with the
activity. Every instance has its own session, so concurrent agent activities never
see each other's vars.

Use `params` in machine-level `vars`; for values from `ctx` use the activity's own
`vars`. Machine-level `vars` render once, when the frame starts: one that reads `ctx`
sees only the initial context (warning SG113).

---

## 12. Reuse

**Submachines** are the unit of reuse. A machine with `params` and final `output`s is
imported under an alias and run with `do: {machine: <alias>, params: …}`.

- Each instance is its own **frame** with its own `ctx`, step counter and visit
  counts. Data flows in only through `params` (deep-copied) and out only through the
  final `output`.
- A submachine can be used any number of times with different parameters, inside
  `parallel` and `map`, and nested to any depth. Import cycles are refused.
- A variant is a parameter, or a submachine for the part that varies. There is no
  inheritance and no text include: the graph you see is the graph that runs.
- **Interfaces.** A machine says which interface it implements (`implements: ./review_round.yaml`):
  another machine, whose params and `output_schema` are the contract. A caller that
  lets the user (or the data) pick the machine binds the pick to the interface --
  `do: {machine: "{{ params.reviewer }}", implements: ./review_round.yaml}` or a
  `type: machine` parameter -- and imports none of the candidates (§5 machine).

**Composite states** group states that share transitions: one `error` transition on
the composite covers everything inside; an event transition on it is offered while
any state inside waits.

---

## 13. Validation

`stategraph_validate_machine`, every save and every run perform the same checks.

| Code | Level | Check |
|---|---|---|
| SG001 | error | A duration (`timeout`, `after`, `backoff`) that is infinite, not a number, or longer than ten years; YAML syntax, duplicate keys, a non-string mapping key (an unquoted `{{ … }}`, or a `true`/`yes` key read as a boolean), a format version other than the integer `1`, schema (unknown key, wrong type, a param default that does not fit its type or enum, a param default or enum that is no JSON data such as an unquoted date), an `events.<name>.data` or `output_schema` that is not a valid JSON schema, YAML nested more than 100 levels deep or expanding through its aliases to more than 100,000 values or 10,000,000 characters of text (an alias inside the node it names counts as too deep), a machine whose file is not `<id>.yaml` |
| SG002 | error | Unknown or duplicate state name; unknown target or `initial`; an undeclared event trigger; a state name code compares with that is no state of the machine (`run.visits["x"]`, `run.visits.get("x", …)`, `"x" in run.visits`, `run.state == "x"`, `run.state in (…)`) |
| SG003 | error | Structure: a choice without `else`; `else` not last; triggers on choice/junction; a final with other keys; `status` on a nested final; a composite with `do` or without `initial`; an internal completion or error transition; a wait state that accepts no event; a cycle of pseudostates only |
| SG004 | error | Python does not compile, or is nested too deeply for Python's parser; unknown name; a name not bound at that place; `{{ }}` in a code field; `params.<name>` not declared; `out.value` (write `out["value"]`), `ctx.a.b` (write `ctx.a["b"]`), `ctx.get(...)` (namespaces have no dict methods); assigning or deleting a field of `params`, `run`, `resources`, `error`, `event`, `activity` or `ending`; `error.cause.type` and the like below any namespace (write `error.cause["type"]`); a companion function that does not exist; a `call` whose `args` the function does not take (no `**kwargs`) or that leaves a required parameter out, a `parse` or `check` function that cannot take the one value -- read from the function's source, a companion's or `module:function`'s, following `from … import`; `python:` outside the machine roots, missing or not UTF-8 |
| SG005 | error | Activity: unknown kind, several kind keys, invalid fields (including decide criteria shapes, per-question keys, a map `as` that shadows a scope name, `by` together with `profile`), a `schema` that is not a valid JSON schema, a computed `agent:`/`tool:`/`by:`/`llm_profile:` other than `{{ params.<name> }}` with an enum (`llm_profile:` also `type: llm_profile`), or with an enum param that is neither required nor has a default; a `map:` expression that is a dict, a set or a text |
| SG006 | error | Submachine: unknown alias, import cycle, an absolute import path, an import outside the machine roots, a machine file that is missing or not UTF-8, missing required or unknown parameter -- for a machine chosen at run time, of its interface; an `implements` ref that does not load |
| SG007 | error | Configuration: an agent (`agent:`, `decide`'s `by:`) that is not configured, not enabled or not an agent, or one that reaches machines (the runner, a machine facade -- use it as a submachine --, an agent that may save, run or control machines, or start such an agent through a SAM), the runner may not call the tool, the tool is a SAM's (use an agent activity), the tool is stategraph's own, an unknown decision profile, a `vars_from` agent that is not configured; (a warning) a semaphore the instance's `semaphores` does not name; two runners claim the machine's folder; a file of the tree lies in a writable folder while the machine runs with another folder's runner (import it from the machine's own folder); (a warning) an agent's literal `tools` pattern that no tool it may call can match |
| SG008 | error | Interface: the machine does not fit the interface it `implements` -- a parameter of the interface missing or of another type, a required parameter the interface does not declare, a root final's output the interface's `output_schema` refuses (the message names it); an imported submachine bound with `implements` that does not implement it |
| SG101 | warning | A state is unreachable from `initial` |
| SG102 | warning | No path leads from a state to a root final |
| SG103 | warning | A loop without `max_visits` on any of its states (a counter guard does not count, §10) |
| SG104 | warning | A transition after an unguarded one of the same trigger never fires |
| SG105 | warning | `ctx.<name>` is read but neither declared in `context` nor assigned |
| SG106 | warning | Impure code in a code field or template |
| SG107 | warning | A data field whose whole value looks like a reference, without braces |
| SG108 | warning | A root machine with `limits.timeout`, `limits.concurrency`, `limits.max_cost` or `limits.max_output_tokens` used as a submachine |
| SG109 | warning | A state completes (it has `do`, or a final inside it) but has no completion transition: should it complete, the run fails with `no_transition` |
| SG110 | warning | `retry.errors` names an error type the engine does not raise, or `interrupted` (never retried) |
| SG111 | warning | `agent:`: the agent it offers cannot run (`task_param`, a required param without default left out, a fixed `params` entry the machine does not declare or whose value does not fit its type or enum), or another server or a config entry of this machine holds its name -- the machine itself runs |
| SG112 | warning | An event transition on a state that never waits (it has `do`, or completes at once): events are taken only while a wait or timer state is active -- put it on a composite around a wait state |
| SG113 | warning | Machine-level `vars` read `ctx`: they render once, when the frame starts, so later changes never reach them -- put ctx values into the activity's own `vars` |
| SG114 | warning | A template of an activity a `parallel`, or a `map` with `concurrency` above 1, runs beside others reads `run.cost` or `run.output_tokens`: its value depends on which sibling ended first, so a resume renders it differently and the run ends `diverged` -- read it in a guard (replayed as recorded) or before the composite |

Every problem names a path (`states.judge.transitions[1].guard`), the file and, when
known, the line.

## 14. Multi-call steps, cleanup, external state

**`sg.tool()` in a call.** An `async` companion function whose first parameter is `sg` may
call tools: `await sg.tool("report_json_manage_json", {"operation": "read", ...})`. A sync
function runs in a worker thread: it can only return `sg.tool(...)`, not run it (§5 `call`)
-- comparing or reading what it gives raises, and one it calls without returning fails
the call.

- Each call is journaled as a child tool activity (`<key>/t.<n>`, path
  `<call path>/<tool>`, e.g. `review/store_read`: mocks answer by that path, `$visits` for
  repeated calls).
- The function runs again from the top on a resume: finished calls replay, so it must be
  deterministic apart from these calls. `args` is data, not a template.
- A call in flight at a crash raises `interrupted` unless `idempotent=True`; catch it
  with `except sg.Error as exc:` and reconcile. Tool failures are `sg.Error` too.
- `raise sg.Error(type, message, data=..., resumable=True)`: a failure outside the machine
  that will change (a budget used up until its window resets). No error transition takes it
  and no retry: it stops the run as `failed`, and a resume runs this call again -- the steps
  before it and a fan-out's items that ended replay, siblings it cancelled (`fail: fast`) run
  again from where they stood. Not in a frame with resources (nor a cancelled sibling's): that
  resume is refused, fork instead
  (docs/stategraph_design.md §5.3).
- Use it for steps whose data must not pass through `ctx`: read documents, map them,
  write a row, check it.

**`sg.live` in a call.** Objects the Python caller handed the run (§5 `call`), for work
that cannot go through tools or the journal -- the caller's pipeline instance.

- What the function returns is journaled like any `out`: a resume replays a finished call
  and never reaches the object again. One in flight at a crash runs again from the top --
  with the objects the resume handed, or none.
- Their state is the caller's, not the run's: a fork or a replay does not restore it. Keep
  what decides a transition in `out` and `ctx`, not in the object.

**`finally`.** An activity on a state or on the machine.

- It runs once per exit of its state, however the state is left: a transition (after it
  committed, before the target's `do` -- also on the initial entry), an unhandled error,
  terminate, the run timeout, a failing parallel sibling. The machine's `finally` runs when
  the frame ends. Innermost first.
- It reads `ending.reason` (`transition`, `finished`, `failed`, `cancelled`),
  `ending.state` and `ending.error`; it cannot change `ctx`; its result is dropped. A root
  final with `status: failed` ends the frame with reason `failed` and `ending.error` =
  `{type: final, message: "ended in the failed final state <name>"}`.
- A failing `finally` is journaled and traced (`finally_failed`); the exit goes on.
- It does not run when the process stops -- the run is `interrupted`, and the resume
  completes the ending. After a terminate it runs although the run is cancelled (60 s unless it
  has a `timeout`, counted from the terminate; one the bound cuts ends `timeout` and is not run
  again after a crash); agents and decisions there are called without the run's cancellation token.
  Under a cancelled caller (the agent facade's request, or one above it) a `finally` has 10 s,
  not 60: the platform then force-cancels the caller's request tree, the `finally`'s tool
  calls and agent runs included. Keep it short.
- A terminate that arrives while a `finally` runs lets it finish (and the rest, within the
  60 s); a second terminate is ignored, and the run's timeout no longer fires. Nothing pauses
  an ending run: breakpoints stay silent, a held pause lets go. After a crash each frame ends
  where it stood when the terminate came, so the `finally` of the states it stood in runs, not
  of the states a transition after it would have entered. No `finally` runs once a resumed run
  diverged, and the run ends `diverged` even if a call catches that error. Mock paths: `<state>/finally`,
  and the machine's `<machine id>.finally` (under a submachine: `<calling state>/<machine id>.finally`).

**`resources`.** Per-frame external state, e.g. a store namespace per run.

```yaml
resources:
  store:
    open:  {call: namespace_for, args: {run_id: "{{ run.id }}"}}
    fork:  {call: copy_store, args: {source: "{{ fork_source }}", run_id: "{{ run.id }}"}}
    close: {tool: report_json_manage_json, args: {operation: list, namespace: "{{ resources.store }}"}}
vars: {json_namespace: "{{ resources.store }}"}
```

- `open` runs when the frame starts (before `vars`), in declaration order; its result is
  `resources.<name>` everywhere in the machine. A resume replays it. A resource that was
  never opened (its `open` failed) reads as `null`: a `finally` can check it.
- `fork` runs instead of `open` in a forked run's root frame; without it a fork opens
  afresh. `close` runs when the frame ends, in reverse order, like a `finally`.
- A fork's root frame opens its resources at the fork point -- before anything of that step
  runs, never past the source's journal -- not at its start: its `fork` (and `open`) sees `ctx`
  as the source had it there -- copy exactly the documents it names, not the whole store. Before
  it, while the prefix replays, `resources.<name>` reads the value the source had at each step
  (a fork of a fork: its source's history). After it, every value of the runs before it in `ctx`
  and `vars` is replaced by the fork's, strings containing it too: the live part works on the
  fork's store. A fork at step 0 opens at its start. A fork point on a top-level final, or a fork
  that ends before its fork point, opens nothing; a fork root that never began its live part runs
  no `finally` (its source did) and closes only what it opened.
- Replay compares hashes with each resource value replaced by a token, so a fork with its
  own namespace still replays its prefix. Make resource values distinctive ids: strings of
  6+ characters, whole objects and lists, and the 6+-character strings inside them are
  replaced; numbers are not.
- An `open` or `fork` sees only the resources declared before it.

**`vars` as one template.** `vars: "{{ {**ctx.vars, 'phase': 'idee'} }}"` passes a whole
object (machine or agent activity); it must render to an object of names (else
`template_failed`; a string that is not exactly one template is SG005).

