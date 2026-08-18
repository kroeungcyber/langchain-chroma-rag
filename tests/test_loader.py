from pathlib import Path

from lcrag.loader import load_directory

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_load_directory_finds_pdfs_and_sets_metadata():
    docs = load_directory(SAMPLES)
    assert len(docs) > 10
    for doc in docs:
        assert doc.metadata.get("source", "").endswith(".pdf")
        assert "page" in doc.metadata


def test_load_directory_missing_path_raises(tmp_path):
    import pytest

    from lcrag import loader

    with pytest.raises(FileNotFoundError):
        loader.load_directory(tmp_path / "nope")


def test_load_directory_no_pdfs_raises(tmp_path):
    import pytest

    from lcrag import loader

    (tmp_path / "empty.txt").write_text("hello")
    with pytest.raises(ValueError):
        loader.load_directory(tmp_path)
