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


def test_local_export_uses_watched_ratings_diary_and_taste(tmp_path):
    (tmp_path / "inputs").mkdir()
    (tmp_path / "outputs").mkdir()
    (tmp_path / "inputs/watched.csv").write_text(
        "Name,Year,Letterboxd URI\nSolaris,1972,https://boxd.it/solaris\nThe Odyssey,2026,https://boxd.it/odyssey\nUnknown,2000,https://boxd.it/unknown\n"
    )
    (tmp_path / "inputs/ratings.csv").write_text(
        "Name,Year,Letterboxd URI,Rating\nSolaris,1972,https://boxd.it/solaris,4.5\n"
    )
    (tmp_path / "inputs/diary.csv").write_text(
        "Name,Year,Date,Watched Date,Rating\nSolaris,1972,2026-01-02,2026-01-01,4.5\n"
    )
    (tmp_path / "outputs/universe_with_tmdb_features.csv").write_text(
        "Name,Year,tmdb_id,original_language,genres,production_countries,runtime,overview,people_text,poster_path,vote_count,popularity,private_note\n"
        "Solaris,1972,593,ru,Science Fiction|Drama,SU,167,A psychologist investigates a space station.,Andrei Tarkovsky|Donatas Banionis,/solaris.jpg,100,10,secret\n"
        "The Odyssey,2026,1698863,en,Adventure,US,86,A smaller catalogue mix-up.,Someone Else,/other.jpg,10,1,secret\n"
        "The Odyssey,2026,1368337,en,Adventure|Drama,US,173,Odysseus sails home.,Christopher Nolan|Matt Damon,/odyssey.jpg,4000,300,secret\n"
    )
    (tmp_path / "outputs/universe_umap_coords.csv").write_text("um1,um2,um3\n0,0,0\n10,4,0\n2,8,0\n")
    (tmp_path / "outputs/films_with_predictions.csv").write_text("Name,Year,tmdb_id,pred\nSolaris,1972,593,4.2\n")

    archive = export.export_local(tmp_path, score=False)
    export.validate(archive)
    assert archive["mode"] == "personal"
    assert len(archive["films"]) == 3
    solaris = next(film for film in archive["films"] if film["title"] == "Solaris")
    odyssey = next(film for film in archive["films"] if film["title"] == "The Odyssey")
    unknown = next(film for film in archive["films"] if film["title"] == "Unknown")
    assert solaris["id"] == "tmdb-593"
    assert solaris["rating"] == 4.5
    assert solaris["director"] == "Andrei Tarkovsky"
    assert solaris["language"] == "Russian"
    assert solaris["viewings"] == ["2026-01-01"]
    assert solaris["prediction"] == 4.2
    assert solaris["taste"]["cluster"] == "Science Fiction"
    assert odyssey["id"] == "tmdb-1368337"
    assert odyssey["director"] == "Christopher Nolan"
    assert unknown["rating"] is None
    assert unknown["taste"] is None
    assert "private_note" not in json.dumps(archive)
    assert "secret" not in json.dumps(archive)
