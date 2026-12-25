"""API keys: the file format, and edits while the server runs."""

from pathlib import Path

import pytest
from structlog.testing import capture_logs

from anybatch.server.auth import KeyFile, SharedKey, parse_keys


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "clients.keys"
    _ = path.write_text("# clients\n\nmobile-app: key-1\nbilling: key-2\n")
    return path


@pytest.mark.parametrize("header", ["", "Bearer", "Bearer ", "Bearer wrong", "Basic key-1", "key-1", "Bearer кл"])
def test_wrong_header_is_rejected(path: Path, header: str) -> None:
    assert KeyFile(path).identify(header) is None
    assert SharedKey("key-1").identify(header) is None


def test_each_key_belongs_to_its_client(path: Path) -> None:
    keys = KeyFile(path)
    assert keys.identify("Bearer key-1") == "mobile-app"
    assert keys.identify("Bearer key-2") == "billing"


def test_removed_key_stops_working_at_once_and_others_continue(path: Path) -> None:
    keys = KeyFile(path)
    with capture_logs() as logs:
        _ = path.write_text("billing: key-2\nnew: key-3\n")
        assert keys.identify("Bearer key-1") is None
        assert keys.identify("Bearer key-2") == "billing"
        assert keys.identify("Bearer key-3") == "new"
    assert [(entry["event"], entry["clients"]) for entry in logs] == [("api_keys_reloaded", ["billing", "new"])]


def test_replaced_link_is_noticed(tmp_path: Path) -> None:
    # Kubernetes updates a mounted secret by pointing a link to a new directory.
    old, new, link = tmp_path / "old", tmp_path / "new", tmp_path / "link"
    _ = old.write_text("a: key-1")
    _ = new.write_text("a: key-2")
    link.symlink_to(old)
    keys = KeyFile(link)
    link.unlink()
    link.symlink_to(new)
    assert keys.identify("Bearer key-1") is None
    assert keys.identify("Bearer key-2") == "a"


@pytest.mark.parametrize("content", ["mobile-app key-1", "", None], ids=["typo", "empty", "deleted"])
def test_unusable_edit_keeps_the_previous_keys_and_is_logged_once(path: Path, content: str | None) -> None:
    keys = KeyFile(path)
    with capture_logs() as logs:
        if content is None:
            path.unlink()
        else:
            _ = path.write_text(content)
        assert keys.identify("Bearer key-1") == "mobile-app"
        assert keys.identify("Bearer key-2") == "billing"
    assert [entry["event"] for entry in logs] == ["api_keys_not_reloaded"]
    assert "key-1" not in str(logs)
    _ = path.write_text("billing: key-2")
    assert keys.identify("Bearer key-1") is None


def test_client_may_have_two_keys_while_it_switches() -> None:
    assert list(parse_keys("app: old\napp: new").values()) == ["app", "app"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a: secret\nsecret", "line 2: expected 'name: key'"),
        ("a:", "line 1: expected"),
        (": secret", "line 1: expected"),
        ("my app: secret", "line 1: expected"),
        ("a: secret two", "line 1: expected"),
        ("a: secret\nb: secret", "line 2: another client already has this key"),
        ("# nothing", "no keys"),
    ],
)
def test_wrong_file_is_explained_without_quoting_keys(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as caught:
        _ = parse_keys(text)
    assert "secret" not in str(caught.value)
