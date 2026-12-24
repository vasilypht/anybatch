---
name: code-documentation
description: Write docstrings, code comments, script headers, and comments in generated configuration that explain contracts and decisions. Use whenever you write or change Python modules, functions, or classes, shell scripts, or templated config files, and when the user asks to document or review documentation in code.
---

# Code documentation

Documentation in code is for the next maintainer. It states what the code promises and why it is built this way, so they do not have to reverse-engineer the decision or undo it by mistake. Write in English unless the project's AGENTS.md says otherwise.

## Coverage

- **MUST** give every module, class, function, and method a docstring, private ones included. In Python, document constructor parameters in the class docstring and give `__init__` none of its own; dunder methods with behavior, such as `__repr__`, `__call__`, `__enter__`, get one too.
- **MUST** make each docstring say more than the name. Besides the summary, document every parameter and the return value with their meaning, and add a paragraph on behavior whenever the summary leaves a question open. Go into detail for public APIs and for logic that is easy to get wrong; a small helper still gets its sections, kept short.
- Where the project's linters check docstrings (Ruff `D`, `pydoclint`), run them on changed files and fix what they report.

## What to write

- **MUST** describe the contract, not the implementation: what goes in and comes out, units, ordering, allowed values and sentinels (`-1` for a dynamic axis), what an empty result or `None` means, which errors a caller can expect and when, and guarantees such as idempotency or thread safety.
- **MUST** explain a non-obvious decision where it is made: the reason, and what goes wrong without it. "umask 022: a hardened root umask of 077 would make the files unreadable for the service user" is a reason; "set umask" is not.
- When an obvious alternative was rejected, say why, with evidence when there is any, such as a measurement, an incident, or a library behavior. This keeps the next maintainer from switching back.
- Call out privacy and security properties where they hold: what is never logged, what must not be exposed, which default leaks secrets.
- Prefer a concrete example to a paragraph: a sample input and output, a rendered line, a command to run, a small table of cases.

## Diagrams

- Add an ASCII diagram when the structure is easier to see than to read: data flowing through stages or merging from several sources, a state machine, a table of outcomes, tensor shapes through a pipeline, the order of steps across processes.
- Put it where the structure is described: a module or class docstring, or a comment above the code it explains. Use a literal block (`::`) in docstrings.
- Keep it within the project's line length and plain ASCII or box-drawing characters that render in a terminal. Leave it out when it would not fit or would only repeat one sentence.

```
structlog.get_logger().info(...) ──┐
                                   ├─> shared processors ──> renderer ──> stdout
logging.getLogger("uvicorn")...  ──┘
```

## Marked comments

Use these prefixes, which the Better Comments extension for VS Code highlights, and nothing else:

| Prefix | Use for |
| --- | --- |
| `TODO(owner):` or `TODO(#issue):` | Planned work, always with a person or an issue |
| `!` | A warning a maintainer must not miss: "! Do not reorder: the second write must win" |
| `?` | An open question, only with an issue, and only when the user agreed to leave it; ask instead when you can |
| `*` | The one key point of a long block, rarely |

Do not commit commented-out code; version control keeps the old version.

## What to leave out

- Do not restate the code, the name, or the type. "Return the user" on `get_user() -> User` adds nothing.
- Do not narrate how the change was made, and do not keep TODOs without an owner or issue. History belongs in the commit message, unless it explains a line that would otherwise look wrong, such as a compatibility rule for an old package version.

## Keep it true

- **MUST** keep references real. File names, commands, functions, options, environment variables, and pointers such as "see the module docstring" must exist and say what is claimed. After renaming something, search the repository for the old name in docs, comments, usage text, and error messages, and update them in the same change.
- **MUST** update documentation of code you change in the same change: parameters, usage, defaults, error conditions. Do not rewrite documentation of code you did not touch unless asked; report a stale or wrong passage you notice instead.
- **MUST** make error messages actionable: what is wrong, and what to run or set to fix it.

## By language

- Python modules, functions, classes, and doctests: [Python docstrings](references/python-docstrings.md).
- Shell scripts and templated configuration files: [shell scripts](references/shell-scripts.md).
