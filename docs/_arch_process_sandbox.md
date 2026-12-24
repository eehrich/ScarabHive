# Process Sandbox: How a Command Is Confined

For whoever changes `src/agent_system/utils/process_sandbox.py` or one of its backends. How to configure it is in the
terminal's guide ("What an agent can run", Confinement).

`PathSandbox` judges paths this process opens itself. Once `bash -c` runs, no check of its arguments binds it any more:
the process sandbox hands the kernel a process that cannot reach outside its workspace.

## The contract

`confine(argv, cwd=..., env=...)` returns the argv and the environment to spawn instead. Where no backend can enforce
the mode it raises `SandboxUnavailable`; it never returns the argv unconfined, because the caller would stop checking.
The policy travels with the call, not with the backend: two callers may confine under different modes at the same time.

A caller builds its sandbox with `ProcessSandbox.from_config` (the constructor resolves and checks nothing), gives
`default` the setting of the config it runs with, logs `unconfined_because` (`warn_once`), and spawns what `confine`
returns: its argv with its environment, the same `cwd`, in a process group of its own. `confine` may probe the host and
read files, so it does not run on an event loop.

| Mode | Files |
|---|---|
| `read-only` | the process may not modify files |
| `workspace-write` | it may modify files in the workspace root and in `writable_roots` |
| `danger-full-access` | no restriction |

A mode speaks about files. `network_access: false` cuts the network, `readable_roots` narrows what can be read; no
other system call or device is restricted. A backend that cannot hold a setting refuses it (`unsupported_settings`).
Both confining modes hide the installation's private places (`path_sandbox.private_places`) for reading and writing,
and leave a process what it needs to run: the harmless devices, its terminal, a temp directory.

The backend is chosen by platform, never by configuration, so no config can ask for a weaker one.

| Host | Backend | Enforcement |
|---|---|---|
| Linux | bubblewrap | full |
| macOS | Seatbelt (`/usr/bin/sandbox-exec`) | partial |
| Windows | an account per project, after `agent-cli sandbox setup` | partial |

A block without a mode takes `processes.sandbox` (`default_mode`). `auto` confines where the host can and otherwise
runs the command unconfined and says once what is missing: refusing would stop every command on Windows, in most
containers and on macOS. A mode a block names is never downgraded.

## Modules

`sandbox_core` (shared types, private places, why no backend is usable) ← `sandbox_git` (the `.git` rules) ←
`sandbox_bwrap`, `sandbox_seatbelt` (one backend each, with its probe) ← `process_sandbox` (`ProcessSandbox`, the
defaults, the choice of the backend). `windows_sandbox` holds the accounts and `windows_sandbox_starter` what runs in
them; both describe themselves at their top.

## What no backend binds

- **Asking somebody else.** A confined process can ask an unconfined one over its socket to act for it: a tmux server,
  an ssh agent, systemd over D-Bus. Seatbelt closes the macOS channels it can name (below).
- **Links left behind.** An unconfined tool that writes into the workspace follows a link a command left there.
- **Repositories in a subfolder.** The workspace's own `.git` is read-only, or with `git_writable` its hooks and config
  are; protecting nested ones would forbid `git clone`. Under bubblewrap `git_writable` is no boundary: a
  `.git/commondir` a command writes sends the next git to a directory of the command's own.
- **The rest of the workspace.** A Makefile, package scripts or an `.envrc` are code the user may run unconfined later;
  so is a hook the config already points into the workspace (`core.hooksPath`).

## bubblewrap (Linux)

The whole mechanism is the argv in front of the command. bwrap applies binds in order, a later one wins: the root
read-only, then /dev, /proc and a private /tmp, then the workspace, last the masks over the private places.

| Option | Why |
|---|---|
| `--new-session` | Takes the command off the caller's terminal, where it could push keystrokes (TIOCSTI, CVE-2017-5226) for the next prompt to run unconfined. The price: the terminal's Ctrl+C reaches bwrap alone. |
| `--die-with-parent`, `--unshare-pid` | The end of bwrap ends the command; the end of its pid namespace ends all that the command started. `ps` and `kill` see the sandbox only. |
| `--unshare-ipc` | System V shared memory has no path a mount could hide. |
| `--cap-drop ALL` | As root, a command with capabilities unmounts the masks and remounts the root writable. |
| `--unshare-user --disable-userns` (root, bwrap 0.8) | In a user namespace of its own a command has the capabilities back. |
| `/proc/sys` and others read-only (root) | The kernel asks for the uid there, not for a capability: `core_pattern` names a program the host's kernel runs as root. |
| `--unshare-net` with a seccomp filter (`network_access: false`) | A network namespace does not separate every socket family: AF_VSOCK reaches the host of a virtual machine. io_uring and foreign ABIs are closed because they open sockets past the filter. |
| an empty `/run` (`network_access: false`) | The host's services listen there: the resolver over D-Bus, a docker socket. |

Only what exists when the command starts is covered: a `.git` or a companion file of the user store that is made later
is not.

A server that runs as root is left with the rights of the files' owner, so its commands cannot write another user's
workspace. It may still ask the host's services over their sockets: do not run the server as root where a command is
not trusted.

WSL with Windows interop on counts as no backend: interop hands every Windows program to `/init`, which starts it on
Windows, outside any namespace.

## Seatbelt (macOS)

The profile is constant text and every path a parameter, so no folder name can change its syntax. Among rules with a
filter the last match wins; a rule without a filter only sets the default of its operation. So the denials come last.
Checked on macOS 27, except where noted.

| Rule | Why |
|---|---|
| `file-write*` denied, the workspace and the temp directory allowed | what bubblewrap's binds do |
| other pseudo-terminals closed (`com.apple.sandbox.pty`) | a process could read the pending input of the user's other terminals, or hang them up with `revoke()` |
| the ioctl `TIOCSTI` denied | what `--new-session` does; `sandbox-exec` has no `setsid` |
| the fcntl `F_SETPROTECTIONCLASS` denied | it works on a descriptor opened for reading and can lock the user out of the file; `file-write*` does not cover it |
| `user-preference-write` denied | cfprefsd writes a preference domain for any client that asks |
| `launchservicesd`, `quarantine-resolver`, `runningboard` closed | `open -a` starts an application outside the sandbox; LaunchServices falls back from the first to the second, and without the third launchd still spawns it, suspended |
| `appleevent-send` denied | an application that is already running could be asked. Not checked: that would have sent events to the user's applications |
| signals to the same sandbox only | SIGCONT woke that suspended application. The price: a command cannot signal a process an earlier command started; `kill_process` of the terminal can |
| hooks, config and `commondir` of `.git` | as under bubblewrap. The rules for a read-only `.git`, for `commondir` and for the private places have not run on macOS; one that does not compile fails the probe |

What differs from bubblewrap:

- **The temp directory is the user's own.** Seatbelt cannot mount anything, and `mktemp(1)` writes to
  `DARWIN_USER_TEMP_DIR` whatever `TMPDIR` says. It is shared with the user's other processes, the API's staged uploads
  included. That is why the enforcement is partial.
- **/tmp and /var/tmp stay read-only.** bash 3.2 keeps here-documents there and falls back to the working directory; so
  in `read-only`, or outside the workspace, `cat <<EOF` fails. zsh's fail either way.
- **The host's /tmp stays visible**, and its sockets connectable.
- **Paths are compared without regard to case**, also on a case-sensitive volume, where a case variant of the workspace
  would be writable too: such a workspace is refused (`_case_sensitive_ancestor`).
- **No sandbox inside the sandbox.** Tools that confine their own children fail there, and this backend is unusable
  where ScarabHive itself runs sandboxed. The probe finds that out.
