"""Tests for the static-site export (no network or private data)."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("export_site", Path(__file__).parents[1] / "scripts/export_site.py")
assert spec is not None
assert spec.loader is not None
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def test_demo_valid_and_deterministic():
    archive = export.demo_archive()
    export.validate(archive)
    assert len(archive["films"]) == 24
    assert archive["mode"] == "demo"
    assert json.dumps(archive) == json.dumps(export.demo_archive())
    assert any(film["rating"] is None for film in archive["films"])


def test_stable_id_and_nonfinite():
    assert export.stable_id({"tmdb_id": "11.0"}) == "tmdb-11"
    assert export.stable_id({"Name": "Solaris", "Year": "1972"}) == export.stable_id({"title": "solaris", "year": 1972})
    assert export.number("NaN") is None
    assert export.number("6", 0.5, 5) is None


def test_personal_export_preserves_diary_and_unmatched(tmp_path):
    features = tmp_path / "features.csv"
    features.write_text(
        "Name,Year,Rating,tmdb_id,overview,poster_path,private_note\nSolaris,1972,4.5,593,Sci-fi,/image.jpg,private\n"
    )
    diary = tmp_path / "diary.csv"
    diary.write_text(
        "Name,Year,Date,Watched Date\nSolaris,1972,2026-01-02,2026-01-01\nSolaris,1972,2026-02-02,2026-02-01\nUnknown,2000,2026-02-10,2026-02-08\n"
    )
    archive = export.export_personal(features, diary)
    export.validate(archive)
    assert len(archive["films"]) == 2
    film = next(f for f in archive["films"] if f["id"] == "tmdb-593")
    assert film["viewings"] == ["2026-01-01", "2026-02-01"]
    assert "private_note" not in json.dumps(archive)
