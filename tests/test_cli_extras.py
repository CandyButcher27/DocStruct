import pytest

from docstruct import cli


def _raise(name):
    def f(args):
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)
    return f


def test_missing_extra_prints_install_hint(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cmd_index", _raise("chromadb"))
    assert cli.main(["index", "a.pdf", "--db", "x"]) == 1
    assert 'pip install "docstruct-rag[retrieval]"' in capsys.readouterr().err


def test_unknown_missing_module_still_raises(monkeypatch):
    monkeypatch.setattr(cli, "_cmd_visualize", _raise("not_an_extra"))
    with pytest.raises(ModuleNotFoundError):
        cli.main(["visualize", "a.pdf", "--out", "b.pdf"])
