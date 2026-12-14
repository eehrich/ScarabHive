# coding_cli

Hands programming tasks to Claude Code: each task is one headless Claude Code process on the operator's
subscription (the Claude Code login of the account ScarabHive runs under), in a fresh git worktree of a listed
repository. What the run changed is committed on a branch of its own; nothing is merged or pushed. Runs are locked
down (no MCP server but those the operator names per workdir, a fixed tool list, no shell unless allowed, files with
secrets kept out of the worktree), only listed users start them, and none starts while a subscription window is at
or past the configured share (`max_window_utilization`). A long run goes on in the background and wakes the session that started it.

With `cli: antigravity` an instance runs Google's Antigravity CLI (`agy`) instead, on its Google login: same tools
and answers, no shell, web search in every run (its workdirs say `web: true`), no MCP server but the gateway (below),
a subscription guard on agy's own `/usage` report (only the windows of the run's model group count; it holds back at
an empty window by default). Tasks over `agy`'s ~55,000-token single-message bound are automatically outsourced into
run-scoped parts that `agy` reads through the gateway (`read_task_part`) whenever an MCP gateway serves in this
process.

A workdir's `gateway` hands its runs tools of this installation through the `mcp_gateway` plugin: a grant per run,
revoked at its end, held to the run's tool bindings (`pin`). Both CLIs reach it. With `caller: true` the tools are
those of the agent that made the call, run by that agent -- what a CLI that answers as an agent's model
(`llm_coding_cli`) needs.

- **Tools** -- `coding_cli_run_task` (start a run, optionally with a `json_schema` for a structured answer, or
  `resume` an ended one), `coding_cli_get_run`, `coding_cli_cancel_run` and `coding_cli_quota` (the subscription's
  windows, without starting a run). They are offered only when the Claude Code executable and a usable workdir are
  there.
- **Agents** -- `claude_code_agent` and `agy_code_agent`, which only relay work to Claude Code (instance
  `coding_cli`) and to Antigravity (instance `agy_cli`); the coder agent has both tool sets too.
- **Hooks / panel** -- none.

The entry ships in the plugin's own `agents/coding_cli.yaml` (workdirs with `exclude`, `mcp_servers` and `web`,
`allowed_users`, `allowed_commands`, limits such as `max_parallel` and `max_window_utilization`); an agent gets the
tools with `+coding_cli/*` in its tool list.

The full manual -- how a run goes, what a run may do, the tools and their answers, the settings and the known gaps --
is the plugin's guide, `coding_cli.guide`, in the Help panel.
