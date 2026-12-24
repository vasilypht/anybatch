# Commit message examples

## Bug fix

```
Return None from parse_date for an empty string

Import rows with a blank date column crashed the whole import, because
parse_date passed the empty string to date.fromisoformat. parse_int
already treats an empty value as missing; parse_date now does the same.

- parse_date returns None for an empty string; its return type is now
  date | None.
- Whitespace-only and malformed dates still raise ValueError, as in
  parse_int.
```

## Feature with a decision behind it

```
Add retries to send_invoice with an idempotency key

Invoice requests fail on short network outages and the caller drops the
invoice. A plain retry could create a duplicate invoice when the first
request reached the server, so each attempt now carries the invoice id
as an idempotency key, which the invoices API deduplicates on.

- Move the retry loop from fetch_rates into _with_retries: 3 attempts,
  1 s and 2 s backoff, retry on OSError.
- send_invoice uses _with_retries and sends Idempotency-Key.
- fetch_rates behavior is unchanged.

No new dependencies: the service uses the standard library only.
```

## Trivial change

```
Fix typo in the README install command
```

## Pull request

Title: `Add /search endpoint over the SQLite catalog index`

```
Support needs to find products by name. The API cannot load
catalog.json (4 workers do not fit the parsed catalog in 2 GB), so
search reads the SQLite index that build_index.py produces nightly, as
recorded in AGENTS.md.

## Changes

- GET /search?q=... matches word prefixes through products_fts and
  returns up to 50 products, best match first.
- Each query word is quoted before it reaches FTS5, so operators and
  quotes in user input are searched as plain text.
- A blank query returns an empty list.

## Verification

- Ran the search function against an index built from a 1,000-product
  fixture: prefix, multi-word, operator and blank queries.
- Not run: the endpoint under FastAPI (not installed in this
  environment) and the full catalog.

## Notes for reviewers

- Mid-word matches are not supported: "lace" does not find "Shoelace".
```
