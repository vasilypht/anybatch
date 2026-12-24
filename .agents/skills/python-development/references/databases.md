# Databases and migrations

Follow the project's data access layer, session handling, and migration tool. See [security](security.md) for query parameters.

## Queries and transactions

- **SHOULD** Let the operation's entry point, such as a request handler or a job, own the transaction. Pass the session to functions that read or write data and let them leave committing to the owner.
- **SHOULD** Keep transactions short. Avoid calls to other services and user-facing waits while a transaction holds locks.
- **MUST** Enforce invariants that must hold under concurrent writes with database constraints, such as unique, foreign key, and check constraints, and handle the violation. A check in code followed by a write allows two requests to pass the check together.
- **SHOULD** Load related rows in the query that needs them rather than one query per item. Check the number of queries for list and export paths.
- **SHOULD** Add an index together with the query that needs it. On a large table, create it without blocking writes where the database supports that, such as `CREATE INDEX CONCURRENTLY` in PostgreSQL.

## Migrations

- **MUST** Keep each migration compatible with the code versions that run against the database during deployment. Add first and remove later: add a nullable column or a new table, release code that writes and reads it, backfill, then add constraints and remove the old structure in a later release. Rename a column or table the same way. While both structures exist, keep them in sync in both directions: changes the previous release makes to the old column must reach the new one too, through a database trigger or a backfill of changed rows before reads switch, not only of rows where the new column is empty.
- **MUST** Review generated migrations by hand. Check types, defaults, nullability, constraint and index names, and the downgrade when the project supports downgrades.
- **SHOULD** Keep large data changes out of schema migrations. Run them in batches that can resume after a failure and give the same result when repeated.
- **SHOULD** Test a migration against a database that already contains representative data, not only against an empty schema.
