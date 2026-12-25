# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| 0.7.x   | yes       |
| < 0.7   | no        |

Fixes land on the latest release line. There are no backports to older
versions.

## Reporting a vulnerability

Please **do not** open a public issue, pull request or discussion for a
security problem.

Report it privately through GitHub's private vulnerability reporting: open the
repository's **Security** tab and click **Report a vulnerability**
(direct link: <https://github.com/eehrich/ScarabHive/security/advisories/new>).

Include as much of this as you can:

- the version or commit you tested,
- the affected component (core API, a plugin, the web UI, ...) and the
  configuration needed to reproduce it -- **without** real API keys, tokens or
  passwords,
- steps to reproduce or a proof of concept, and what an attacker gains.

We will acknowledge the report in the advisory, keep you updated there, and
credit you in the advisory once a fix is published, unless you prefer not to
be named.

## Scope

ScarabHive runs LLM agents that act through tools, and some tools are powerful
**by design**: `terminal` runs shell commands, `file_ops` reads and writes
files, `ssh_control` runs commands on remote machines. Whoever can talk to an
agent -- and any content the agent reads, such as a web page or a file -- can
make it use the tools it has been granted. Which tools an agent gets is configuration
(`agent_config.tools.allowed` / `blocked` in its YAML).

### Reported as vulnerabilities

- **Authentication bypass**: reaching an endpoint that requires
  authentication without valid credentials; forging or reusing JWTs or API
  keys beyond their intended validity.
- **Privilege escalation**: a `user` or `guest` reaching admin-only endpoints
  or panels; one user reading, changing, stopping or taking over another
  user's sessions or runs; a user running an agent, or using a tool it
  serves, whose `metadata.min_role` their role does not reach.
- **Escaping a boundary the code enforces**: an agent calling a tool its
  `tools.allowed` / `blocked` lists do not grant; a path outside the allowed
  directories of `file_ops` (or another plugin that checks paths); code in
  `script_interpreter` or `tool_script` reaching beyond their restricted
  interpreter, or a `tool_script` script calling a tool its agent is not
  granted; a process leaving the `read-only` or `workspace-write` process
  sandbox where a sandbox backend enforces it.
- **Secret leakage**: API keys from `config/secrets.env` or the environment,
  the JWT signing key, password hashes or API keys exposed through the API,
  the web UI or the logs to someone who is not an administrator.
- **Web vulnerabilities** in the bundled UI or API (XSS, CSRF, open redirects,
  ...) that let one user act as another.
- Vulnerabilities in how ScarabHive uses a dependency. A vulnerability in the
  dependency itself belongs to its upstream project.

### Expected behaviour, not vulnerabilities

- An agent doing what an enabled tool does: running a shell command through
  `terminal`, writing a file inside the allowed directories of `file_ops`,
  and so on -- including when prompt injection made it do so.
- Getting around the command pattern list of `terminal`. It guards against
  accidents and is documented as not being a security boundary
  (`src/plugins/terminal/security.py`); the boundary is whether an agent is
  granted the tool at all.
- Commands running unconfined where nothing confines them: under the process
  sandbox mode `danger-full-access`, with `processes.sandbox: off`, and with
  the default `auto` on a host without a working backend (macOS, Windows
  before its setup, Linux without a working bubblewrap). The log names the
  last of these, the Setup panel also `processes.sandbox: off`; a terminal
  whose own configuration says `danger-full-access` is named by neither.
- On Windows, git that ScarabHive runs in an agent's folder opening a network
  share the repository names (in its config, its `.git` file or the alternates
  of its objects): Windows signs in there as the server's user. Block outgoing
  SMB (port 445) where agents work on repositories you do not trust.
- Anything that requires admin rights: administrators can change the
  configuration and enable any tool.
- Deployments that keep the development values of the shipped
  `config/config.yaml` (see the checklist below).

### Known limitation: data separation between users

Multi-user mode (`auth.enabled`) authenticates users and separates
**sessions** per user. Data that plugins keep for themselves (plugin databases, panels, log
views) is not yet separated per user in 0.7.x. Until it is, treat the users of
one instance as trusted with each other's plugin data, or run one instance per
group of users who trust each other. Reports about session separation are in
scope; reports that only restate this limitation for a plugin's own data are
not.

### Per-agent role gate (`metadata.min_role`)

With `auth.enabled`, an agent whose metadata sets `min_role` (`guest`, `user` or
`admin`) runs only for accounts of at least that role -- on every path a run
starts: `/run`, `/events`, `/chat/command`, sessions created for it, the
OpenAI-compatible API (`openai_api`: not listed as a model, 404
`model_not_found`), sub-agents (sub-agent manager), agents called as tools,
stategraph activities, woken sessions, and each tool the agent itself serves. A
run that cannot be tied to an
account is judged as `anonymous`: refused unless anonymous access is enabled with
a sufficient role (the sub-agent manager and an agent's own tools refuse it
outright). Over HTTP, a refusal answers like an agent that does not exist, except
for the default agent on `/run` and `/events` with no agent named and for
`POST /api/sessions`, which answer 403.
`metadata.visibility` only decides where an agent is listed; it is not an access
control.

The shipped configuration gates every agent with a shell (`terminal`,
`coder_shell`), `coding_cli`, `ssh_control`, a tool that runs arbitrary code
(`blender_execute`, `godot_script`) or file access to the whole checkout at
`admin`: `blender_agent`, `claude_code_agent`, `coder`,
`coder_explorer`, `coder_reviewer`, `coder_tester`, `file_ops_test_agent`,
`coder_ultra`, `gamedev`, `gamedev_tester`, `godot_agent`, `skills_agent`,
`skills_agent_multimodal`, `sysadmin_agent`. `state_graph_agent` and
`state_graph_agent_ui` carry a terminal that a whitelist restricts to one
analysis script (`state_graph_terminal`: one command per call, started in the
directory the server runs from -- the checkout, as every relative path of the
configuration assumes; a whitelisted terminal takes no `cwd` and no `env_vars`
from the model and refuses control characters), and are gated at `user`.
Gate every agent you add with such tools, and every agent with file access to
the checkout or above, to `config/`, to `data/` itself (it holds the user store
and every user's sessions; a folder of the agent's own below it, such as
`data/workspace`, is fine) or with write access to `src/` (the code that runs).
The gate is inherited through `type:`, and `min_role: null` does not lift an
inherited one.

Remaining limits:

- Without `auth.enabled` there are no roles and no gate; the server logs the
  gated agents it cannot enforce at start. Everyone who reaches the port is the
  owner. A browser's requests from other sites' pages are refused, and so are
  host names that are neither `localhost`, an IP address nor listed in
  `auth.trusted_hosts`; over plain HTTP to another machine a browser does not
  say that a link came from elsewhere, so a link is not told apart there. The
  other way round, `GET /events` with a task is refused (405) to any client that
  sends `Sec-Fetch-Mode` as a browser does, Node's `fetch` among them: use
  `POST /events`.
- `agent-cli` and `agent-run` are local and trusted: their default user
  `cli_user` passes every gate there (not in the API, and not while an account
  of that name exists).
- `n8n_agent` is not gated, and what it can do depends on the n8n instance
  (Code and Execute Command nodes).
- `POST /api/sessions` answers a gated agent with a 403 (it accepts names of
  agents that do not exist).
- A config reload moves the gate of running agents; the wake check and the
  start-up warning read the start configuration until a restart.

## Hardening a deployment

- Give the installation its own `auth.secret_key` and the admin its own
  password before the first start: the install scripts do both
  (`python -m agent_system.config.local_layer signing-key`,
  `python -m agent_system.auth.first_admin`). The shipped config holds no
  signing key: it names `${AUTH_SECRET_KEY}`, which the install scripts write to
  `config/local.env`; the shipped config sets no admin password, so the API generates
  one on its first start and shows it on the console once. The config loader expands `${VAR}` placeholders from the
  environment and `config/secrets.env`, e.g. `secret_key: "${AUTH_SECRET_KEY}"`.
  The server does not start with an empty, short (under 32 characters) or
  published key, such as the development key earlier versions shipped
  (`auth.reject_default_secret_key: false` lets a development checkout start
  with an error in the log; the container refuses it regardless). In the
  container the server also does not start with `auth.enabled: false`.
- A browser login is renewed while it is used (an open tab keeps using it) and
  ends 12 hours after its last request and 30 days after the password was entered
  (`auth.access_token_expire_minutes`, `auth.session_max_days`). The session
  cookie is HttpOnly, SameSite=Lax and Secure over HTTPS (`auth.cookie_secure:
  auto`; behind a reverse proxy it reads `X-Forwarded-Proto`). Ten failed
  sign-ins a minute for one account, or fifty from one address, make the next
  try wait (`auth.login_attempts_per_minute`; an address may fail five times as
  often).
- `auth.cors_origins` is empty: no other origin's page reads an answer. List
  only the origins of a front end you serve elsewhere.
- `POST /auth/register` is off: an admin creates the accounts. Switched on
  (`auth.registration.enabled: true`), anyone who reaches the server can create
  a `user` account, held until an admin activates it
  (`auth.registration.require_approval`, on unless turned off).
- Keep the server on the loopback interface and put a reverse proxy with TLS
  in front of it. `docker-compose.yml` publishes the port on `127.0.0.1` only.
- Grant `terminal`, `file_ops`, `ssh_control` and similar tools only to agents
  whose users you would also give a shell. In the provided container, what
  they can reach on disk is the container and what is mounted into it; their
  network access is not restricted.
- On Linux install bubblewrap (`apt install bubblewrap`): the terminals then
  confine their commands to the workspace. Without it they run with all the
  server's user may do. On Windows that takes `agent-cli sandbox setup`, on
  macOS a `sandbox.mode` of the terminal's own. The Terminal sandbox card of the
  Setup panel shows what holds; details in the terminal plugin's guide, "What
  an agent can run". Run the server as a user of its own, not as root.

## Removing data and decommissioning

What the server keeps of a person lies under their account name. Deleting
the account (Users panel, `DELETE /admin/users/{id}`,
`agent-cli users delete <name>`) removes it for good: the sessions with their
sub-agent sessions and backups, the session archive, the files agents handed
over, and what plugins keep by user or by session. A session the person
deletes leaves a copy; it stays unless
`session_archive.backup_retention_days` is set (0 as shipped: kept), which
removes it after that many days. Accounts deleted before
this existed may have left data: `agent-cli users purge <name>` removes it,
and a new account cannot take such a name until it is gone.

An admin can remove all of it and keep the account -- someone has left, and
the account stays for the record: the eraser in the Users panel,
`POST /admin/users/{id}/remove-data`, or `agent-cli users purge <name>` for a
deactivated account. Runs still going in the person's sessions are stopped
first (not from the command line: hence a deactivated account only).

Each person can download what is kept for them as one zip: Settings -> Your
data, `GET /auth/me/export`. It holds the account and its settings, the
sessions as recorded and as markdown, the archive, the handed-over files and
what plugins keep for them (task lists, memories, the OpenAI-compatible API's
responses). Only one's own: the endpoint names no user.

Kept by the server, not by person, and not removed with an account:

- `logs/` -- `security.log` names user and client address per request;
  `agent.log`, `api.log` and `cli.log` run at DEBUG, and with the
  `request_logger` plugin on (off as shipped) they hold previews of prompts
  and answers. They rotate by size (10 MB x 5); `logging.retention_days`
  deletes lines after that many days as well (a day later at most; 0, the
  default, keeps them as rotation does).
- What an agent wrote into a workdir, a repository or a folder outside the
  data directory.
- Lessons in `lessons_learned`: they are kept per agent and shared.
- Images and audio files `comfyui` generated: its output folder is shared. The jobs
  with their prompts are removed.

To take an installation out of service, stop the server. On Windows, if
`agent-cli sandbox setup` ever ran, run `agent-cli sandbox remove --all` as
administrator first: it removes the accounts, their passwords and the rights on
the project folders, and finds them only while the installation is where it was.
Then delete:

1. the data directory (`data/` or `paths.data_dir` / `AGENT_DATA_DIR`): users,
   sessions, archive, every plugin's stores;
2. `logs/`;
3. the secrets: `config/secrets.env`, `config/local.env`, `config/local.yaml`
   (signing key, provider keys);
4. any directory `AGENT_SESSION_STORAGE_PATH` or a plugin's `storage_path`
   points outside the data directory, and the workdirs given to agents;
5. backups of all of these made outside the server.

Revoke the provider API keys at the providers as well: deleting the file does
not end them.
