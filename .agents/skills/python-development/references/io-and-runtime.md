# I/O, resources, configuration, and time

## I/O and resources

- **SHOULD** Use async for I/O in an async project or a new async service. Keep pure computation synchronous and preserve established sync boundaries. Use an async client or a suitable offload mechanism when integrating blocking I/O with an event loop.
- **SHOULD** Give clients, pools, and background tasks an owner and a lifetime appropriate to their use. Reuse resources within the process or event loop they support. Have the owner close resources and await or cancel its tasks during shutdown, including cleanup after cancellation or a partial startup. For example, a FastAPI lifespan context can own the HTTP client shared by request handlers.
- **SHOULD** Set a timeout appropriate to the operation when adding or changing an external network call. When adding or changing retries, check which layers already retry, including clients, proxies, and job runners. Prefer a single retry layer, limit attempts, and retry only transient failures when the operation is safe to repeat.

## Configuration

- **SHOULD** Read configuration once at startup into a typed settings object, for example with `pydantic-settings`. Fail at startup with a message that names the missing or invalid setting rather than at first use.
- **SHOULD** Pass settings, or the values a component needs, from the assembly layer. Avoid reading `os.environ` throughout the code.

## Dates and times

- **MUST** Represent instants with timezone-aware `datetime` values. Store and exchange them in UTC, and convert to a local zone with `zoneinfo` for display or for rules defined in local time, such as a business day. Avoid comparing or mixing naive and aware values.
- **SHOULD** Use `date` for calendar dates without a time of day, such as a birthday or a report period.
- **SHOULD** Pass the current time or date into logic that depends on it, as a parameter or an injected clock, instead of calling `datetime.now()` or `date.today()` inside it.
- **SHOULD** Measure durations and deadlines with `time.monotonic()`, which does not jump when the system clock changes.
