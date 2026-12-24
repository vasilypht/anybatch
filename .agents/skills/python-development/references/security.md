# Security

Treat request data, uploaded files, external API responses, queue messages, and files edited by people as untrusted until validated.

- **MUST** Keep secrets out of source code, tests, fixtures, logs, and error responses. Load them from the environment or a secret store and use placeholders in examples and `.env.example`. Keep the original exception in server logs, not in responses to clients.
- **MUST** Pass untrusted values to SQL, shell commands, and HTML through the mechanism that keeps data apart from code: bound query parameters or ORM expressions, an argument list without `shell=True`, and an autoescaping template. Take dynamic identifiers, such as a sort column, from an allowlist.
- **MUST** Enforce authorization on the server for every operation that reads or changes protected data, including list, search, export, file download, and background paths. Check access to the specific object, not only that the user is signed in. Deny access when the rule cannot be evaluated.
- **MUST** Restrict outbound requests and redirects whose target depends on input to expected schemes and hosts from an allowlist. Accept a redirect target only as a local path or an allowed origin.
- **MUST** Resolve user-supplied file paths, including archive member names, under a fixed base directory and reject any result outside it. Do not load untrusted data with `pickle`, `marshal`, `yaml.load` without a safe loader, or `torch.load` without `weights_only=True`.
- **MUST** Keep personal data and credentials (passwords, tokens, cookies, document contents) out of logs, traces, and metrics. Log stable identifiers instead and mask values that must appear.
- **SHOULD** Bound the size and number of untrusted inputs, such as request bodies, uploads, archive members, and batch items, before processing them.
- **SHOULD** Generate tokens with `secrets` and compare them with `hmac.compare_digest`. Use established libraries for password hashing, signing, and encryption rather than composing primitives.
- **SHOULD** In a review, describe a security finding by the input that reaches the sensitive operation and what an attacker gains from it.
