---
name: commit-messages
description: Write git commit messages and pull request descriptions with a short subject, a paragraph on why, and a bulleted list of what changed. Use whenever you commit, amend or squash commits, open or update a pull request, or the user asks for a commit message or PR description.
---

# Commit messages and pull requests

A commit message tells a future reader why the code changed and what changed, without opening the diff. Write in English unless the repository's AGENTS.md says otherwise.

Before writing, read the staged diff (`git diff --staged`, or the branch diff for a pull request) and the last few messages in `git log`. Describe only what the diff contains and checks that actually ran.

## Scope

- **MUST** keep one topic per commit. If the staged changes mix unrelated topics, such as a fix and an unrelated rename, propose splitting them before committing.
- Follow the repository's conventions where `git log` or AGENTS.md shows them: Conventional Commits prefixes, issue references, sign-off lines, required trailers. Otherwise use the format below without prefixes.

## Commit message

```
<Subject: imperative, up to 72 characters, no trailing period>

<Why: 1-3 sentences on the problem or goal and the main effect.>

- <What changed, one bullet per file or topic, at the level of behavior.>
- <Another change.>

<Optional notes: breaking changes, migrations, follow-ups.>

<Trailers required by the repository or the tool, unchanged.>
```

- **MUST** write the subject in the imperative, as if completing "If applied, this commit will ...": "Add retries to send_invoice", not "Added retries" or "Retries". Name the change, not the activity: "Fix crash on empty date in parse_date", not "Fix bug" or "Update parsing.py".
- **MUST** explain why in the first body paragraph: the problem, the requirement, or the decision behind the change. Do not restate the subject or the list of changes.
- List what changed as bullets. Describe behavior and contracts ("`parse_date` returns None for an empty string"), not line edits ("add an if statement"). Mention a file or symbol when it helps the reader find the change.
- Add a notes paragraph only when there is something to act on: a breaking change, a migration or backfill to run, a new dependency or setting, a known limitation, a follow-up left out on purpose.
- For a trivial change, such as a typo or a formatting fix, the subject alone is enough.
- Wrap the body at 72 characters. Leave one blank line between the subject, each paragraph, and the trailers.
- Do not describe the session that produced the change ("as requested", "I ran", "this commit"). Write about the code.

## Pull request description

Title: the same rules as a commit subject. Body:

```
<Why: 1-3 sentences on the problem or goal. Link the issue if there is one.>

## Changes

- <What changed, grouped by topic.>

## Verification

- <Each check that ran, with its result.>
- <Checks that failed or were not run, and why.>

## Notes for reviewers

- <Risks, migrations, new dependencies, configuration or permission changes, open questions.>
```

- **MUST** list in Verification only checks that actually ran, and say which failed or were not run and why. Never write "tested" without saying how.
- Leave out "Notes for reviewers" when there is nothing to flag. Always call out database migrations, access control changes, new dependencies, and deployment configuration there.
- When the branch changes after review, update the description so it matches the final diff.

See [examples](references/examples.md) for a bug fix, a feature, a trivial change, and a pull request.
