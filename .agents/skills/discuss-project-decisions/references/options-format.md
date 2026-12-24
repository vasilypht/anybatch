# Presenting options

Use the same shape every time options are offered, so the user can find the recommendation, the cost, and the open question at a glance. Write in the user's language; the templates below use English labels, the examples Russian ones.

## Short form

One decision with two or three options. This is the default.

```
<What is being decided and why it matters, in one sentence.>

**Recommended: <option>.** <Why for this project, citing facts from the
code, notes, or request.> <What it costs.>

**Alternative: <option>.** <Its trade-off.> I would choose it if <condition>.

<One question about the fact that would change the choice.>
```

- The first sentence names the decision, not the task: "Where the search index lives", not "Here is how I would add search".
- The recommendation goes first and is labeled in the user's language: **Recommended** or **Рекомендую**. Never put it last or leave it implicit.
- Each alternative ends with the condition under which you would pick it. Leave out an option you would never pick; it is noise.
- Give the cost of the recommendation too. A recommendation without a cost reads as the only option.
- End with at most one question. If the code or documents answer it, do not ask it.
- When you cannot recommend without the answer, say so and give a provisional choice: "If uploads are only shown in the list, I recommend …".

## Full form

Several related decisions, or more than three options for one decision.

- Number the decisions, most consequential first, at most three per message. Write each in the short form, then put the questions together at the end.
- Use a table only when three or more options are compared on three or more criteria. The labeled recommendation still comes before the table, and the table has no cell that only restates a name.

```
1. <Decision>

   **Recommended: …** … **Alternative: …** … I would choose it if …

2. <Decision>

   …

Questions:
- <fact that changes decision 1>
- <fact that changes decision 2>
```

## Multiple-choice question tool

When the session offers a question tool, such as `AskUserQuestion` in Claude Code.

### Dialog or text

A dialog has room for a label and one line per option, not for the reasoning behind a recommendation.

- Use the dialog alone when each option and its cost fit in one line, such as choosing between two known libraries or a file location.
- When the choice needs the reason and the cost of the recommendation explained, write the short form first in text, then open the dialog to collect the answer. The dialog repeats the options; the text carries the reasoning.
- Use text alone when there are more than four real options, when the answer is a value rather than a choice (a threshold, a name), or when there is no question tool.

### Filling it in

- Ask one question per decision, at most four per call.
- Give two to four options. The tool adds a free-text "Other" answer itself; do not add an "Other" option.
- Put the recommended option first and append "(Recommended)" or «(Рекомендую)» to its label.
- Keep labels to a few words and descriptions to one line: the trade-off or the condition, not a repeat of the label.
- Keep the header chip short (the tool allows 12 characters): "Storage", «Хранилище».
- Allow several answers (`multiSelect`) only when the options do not exclude each other, such as which checks to add. A recommendation still comes first.
- State the facts the question depends on inside the question itself; the user may see only the dialog, not the text written before it.

## When not to use this

Routine choices get no options at all (see [routine or borderline](../SKILL.md)). A simple yes-or-no confirmation, such as whether to proceed with an agreed plan, does not need the template.

## Example: short form

User: «Добавь rate limiting на публичное API.»

> Где хранить счётчики запросов: от этого зависит, будет ли лимит общим для всех воркеров.
>
> **Рекомендую: Redis, который уже есть для сессий.** У нас 2 воркера, и общий счётчик в Redis держит лимит 100 запросов в минуту на ключ точно, а не 200. Цена: каждый запрос к API делает один лишний поход в Redis, примерно миллисекунду, и при недоступном Redis нужно решить, пропускать запросы или отклонять.
>
> **Альтернатива: счётчик в памяти каждого воркера.** Нет зависимости от Redis, но реальный лимит удваивается и сбрасывается при рестарте. Выбрал бы его, если лимит нужен только от случайных всплесков, а не как условие тарифа.
>
> Лимит 100 в минуту — это условие тарифа для клиентов или защита от перегрузки?
