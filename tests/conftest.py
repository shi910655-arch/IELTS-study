import pytest

from ielts_study import usage


@pytest.fixture(autouse=True, scope="session")
def _dictionary_database():
    """The grammar rules look words up in data/ecdict.db, which is built from ecdict.csv the first time the
    dictionary opens. Build it before any test, so results don't depend on which test runs first: on a fresh
    checkout (CI) the grammar tests used to run before anything had opened the dictionary, and failed."""
    from ielts_study import dictionary

    if dictionary.CSV_PATH.exists():
        dictionary.build_database(log=lambda *a: None)


@pytest.fixture(autouse=True)
def _usage_file(tmp_path, monkeypatch):
    """API usage from fake requests goes to a temporary file, never to data/api_usage.json."""
    monkeypatch.setattr(usage, "PATH", tmp_path / "api_usage.json")


@pytest.fixture(autouse=True)
def _standard_offline_engine(monkeypatch):
    """Tests run the Argos path even on a Mac that has the enhanced model installed."""
    from ielts_study import local_mt

    monkeypatch.setattr(local_mt, "ready", lambda: False)


@pytest.fixture(autouse=True)
def _grammar_book(tmp_path, monkeypatch):
    """Grammar mistakes from tests go to a temporary file, never to library/grammar.json."""
    from ielts_study import grammar

    monkeypatch.setattr(grammar, "BOOK_PATH", tmp_path / "grammar.json")
