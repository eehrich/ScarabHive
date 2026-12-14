# Setup

What an installation still lacks -- the API keys the configuration names, whether the admin still opens with a
publicly known password, whether logins are signed with a known key -- and one short request to see whether the chat
answers. Keys are entered in the panel and saved in this machine's own layer (`config/local.env`,
`config/local.yaml`, never in the repository), never through a tool.

- **Tools** `setup_status` (the state as JSON, never a key's value) and `setup_probe_chat` (one request through an
  LLM profile); administrators only.
- **Panel** Setup (Administration), two tabs. *Installation*: the chat test, the admin password and signing key,
  and every key with its state and a field to enter it. *Models*: profiles and models grouped by service, with a
  filter; one opens in a side panel with a short form (the change shown before it is saved, YAML for the rest).
- **LLM models** -- written into the config file that defines them or into `config/local.yaml`; tools
  `setup_llm_models`, `setup_llm_entry`, `setup_llm_write` (dry run first); and the `llm_curator` agent
  (`agents/llm_curator.yaml`, offered in the chat to admins), a cheap model with web search the panel opens a chat
  with, which brings the entries up to the providers' current models with the user's consent.
- **Prices** -- `setup_llm_price` reads and writes one model's rates in `config/llm_pricing.yaml` (dry run first);
  the curator keeps them current with the models, the average where a model has several prices.
- **Any setting** -- `setup_config_read` (a value by its path of keys, as the merged configuration, the defining file
  and `config/local.yaml` hold it; or the paths a `query` finds) and `setup_config_write` (one value, as YAML text,
  into the defining file or `config/local.yaml`, dry run first, comments kept, never a literal secret, nothing kept
  the configuration would not load with); and the `config_assistant` agent (`agents/config_assistant.yaml`, admins
  only), opened from the panel's *Configuration* card, which reads the documentation, the config schemas and the
  plugins' READMEs and schemas through a read-only `config_docs` file instance and searches the web for outside
  facts.

The server entry comes with the plugin (`agents/setup.yaml`); the panel is admin only by its rule in
`config/security.yaml`. Only `llm_curator` (`setup_llm_*`) and `config_assistant` (`setup/*`) are allowed tools of
it; give another agent `+setup/*` in its tool list.

The full manual -- the panel, both tools with their answers and errors, the endpoints and what the model sees -- is
the plugin's guide, `setup.guide`, in the Help panel.
