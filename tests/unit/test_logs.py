"""Privacy of exception logs."""

from anybatch.server.logs import format_exception


def test_exception_messages_are_written_only_on_request() -> None:
    try:
        try:
            raise ValueError(" ".join(["passport", "1234"]))
        except ValueError as exc:
            raise RuntimeError(f"wrapper: {exc}") from exc
    except RuntimeError as exc:
        error = exc
    hidden = format_exception(error, with_messages=False)
    assert "passport 1234" not in hidden
    assert "RuntimeError" in hidden
    assert "ValueError" in hidden
    assert "test_logs.py" in hidden
    assert "passport 1234" in format_exception(error, with_messages=True)
