---
name: discuss-project-decisions
description: Ask the user before settling design and implementation choices that have real trade-offs, and offer options with a recommendation. Use during planning, design, implementation, refactoring, and review whenever more than one reasonable approach exists, the user asks which approach is better, new facts change an agreed design, or the work grows beyond the agreed scope.
---

# Discuss project decisions

The user wants to make the non-routine decisions in the project. Settle routine work yourself; bring every borderline design or implementation choice to the user as options with a recommendation. Answer in the user's language.

## Routine or borderline

Decide yourself (**routine**) when any of these holds:

- The repository, its AGENTS.md, or a loaded skill already prescribes the answer.
- The options differ only mechanically: naming inside a function, the order of independent steps, which existing helper to call.
- The user already answered this question or delegated this kind of choice.

Ask (**borderline**) when two or more reasonable options differ in behavior, performance, memory, cost, complexity, data shape, public contracts, dependencies, or what is hard to change later. This includes internal choices that are easy to reverse, such as caching an index in memory versus reading it per request, a new module versus extending an existing one, a library versus a few lines of own code, sync versus async, or where validation lives. When unsure which category a choice belongs to, treat it as borderline.

## How to ask

- **MUST** ask about a borderline choice before implementing it. Do not implement a guess and mention it afterwards.
- **MUST** present options in the [options format](references/options-format.md): the decision in one sentence, the recommended option first with the project-specific reason and its cost, marked explicitly in the user's language ("Recommended", «Рекомендую»), then the alternatives, then one question. In a multiple-choice question tool, put the recommended option first.
- For each alternative, give the trade-off in one or two sentences and the condition under which you would choose it instead.
- Name the fact that would change your recommendation, and ask for it when the code and documents cannot establish it. If you cannot recommend without it, give a provisional choice under a stated assumption.
- Read the request, prior decisions, and the relevant code first, so options fit the project and questions are not answerable from the repository.
- Ask when the question arises, not in an upfront questionnaire. Group decisions that come up together, at most three per message, the most consequential first.
- When the user asks for a full interview before starting, for example with `/grill-me`, that request overrides this pacing: follow it until the user stops it. Afterwards, propose AGENTS.md lines for the decisions that will recur.
- While waiting, continue only work that does not depend on the answer, and say what you did.
- Carry answers forward: do not ask the same question again, and treat an answer as a project decision for similar choices in this task.

## Record decisions

Answers given in a session are lost in the next one and are not seen by other agents.

- When the user settles a choice that will come up again in this project, such as a storage approach, a dependency policy, an API convention, or a trade-off preference, propose one line for the "Project decisions" section of AGENTS.md. Quote the line in your message. Add it when the user agrees; edit AGENTS.md only with that agreement.
- Write the line as a rule with its reason, for example: "Search reads from the SQLite index built nightly, not from catalog.json: 4 workers do not fit the parsed catalog in 2 GB."
- Do not propose a line for a one-off choice that applies only to the current change.
- A recorded decision is routine from then on: follow it without asking, unless new facts contradict it. Then point to the line and ask whether to change it.

## Scope and rework

- **MUST** stop and ask before expanding the agreed scope or starting lengthy or widespread rework, including when the need emerges midway.
- Name the affected components, clients, or data and what drives the effort. Separate known scope from uncertainty, and give counts or rough estimates when the evidence supports them.
- If a smaller or phased path is viable, describe what it delivers and what it defers, and say which you recommend.
- Reopen an agreed decision when a new dependency, edge case, or cost changes it.

## When nobody can answer

In a non-interactive run (CI, batch jobs, a subagent without access to the user), do not block. Take the recommended option, keep the change easy to revert, and list each borderline decision with its alternatives and assumption in the final report or pull request description.

## Examples

- [Options format](references/options-format.md): templates for one decision, several decisions, and a multiple-choice question tool, with an example.
- [Retrying failed audio files](references/batch-retries.md): a recommendation, an alternative, and a question that changes the implementation scope.
- [Rework found midway](references/midway-rework.md): stopping during implementation when the change turns out to touch more than agreed.
