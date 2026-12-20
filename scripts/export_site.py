"""Export explicitly selected public film fields to the static cinema archive.

No API calls or dashboard startup. Demo mode is deterministic.
Personal exports are opt-in and must be reviewed before deployment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "website/src/data/archive.json"
LOCAL_PATH = ROOT / "website/src/data/archive.local.json"
SCHEMA_VERSION = 1
POSTER_RE = re.compile(r"/[A-Za-z0-9_-]+\.(jpg|png|webp)")
LANGUAGE_NAMES = {
    "cn": "Cantonese",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Mandarin",
}

# Real film titles, but the viewing history, ratings, clusters, and scores are fictional.
DEMO_FILMS = [
    (
        "Paris, Texas",
        1984,
        "Wim Wenders",
        "English",
        "US",
        145,
        "Drama",
        "A journey through memory and loss.",
        5,
        "Desert light",
    ),
    (
        "In the Mood for Love",
        2000,
        "Wong Kar-wai",
        "Cantonese",
        "HK",
        98,
        "Romance|Drama",
        "Longing and unspoken intimacy in Hong Kong.",
        5,
        "Intimate worlds",
    ),
    (
        "Aftersun",
        2022,
        "Charlotte Wells",
        "English",
        "GB",
        102,
        "Drama",
        "A daughter revisits memories of a childhood holiday.",
        4.5,
        "Intimate worlds",
    ),
    (
        "Stalker",
        1979,
        "Andrei Tarkovsky",
        "Russian",
        "SU",
        162,
        "Science Fiction|Drama",
        "A guide leads two travellers into a mysterious zone.",
        5,
        "Other realities",
    ),
    (
        "Yi Yi",
        2000,
        "Edward Yang",
        "Mandarin",
        "TW",
        173,
        "Drama",
        "A family navigates everyday life in Taipei.",
        4.5,
        "Intimate worlds",
    ),
    (
        "Memories of Murder",
        2003,
        "Bong Joon-ho",
        "Korean",
        "KR",
        132,
        "Crime|Thriller",
        "Detectives investigate a series of unsolved crimes.",
        4.5,
        "Dark investigations",
    ),
    (
        "The Conversation",
        1974,
        "Francis Ford Coppola",
        "English",
        "US",
        113,
        "Thriller|Drama",
        "A surveillance expert confronts his conscience.",
        4,
        "Dark investigations",
    ),
    (
        "The Red Shoes",
        1948,
        "Michael Powell & Emeric Pressburger",
        "English",
        "GB",
        135,
        "Drama|Romance",
        "A ballerina is torn between art and love.",
        4.5,
        "Intimate worlds",
    ),
    (
        "Perfect Days",
        2023,
        "Wim Wenders",
        "Japanese",
        "JP",
        124,
        "Drama",
        "Ordinary routines reveal the quiet texture of life.",
        4.5,
        "Desert light",
    ),
    (
        "Burning",
        2018,
        "Lee Chang-dong",
        "Korean",
        "KR",
        148,
        "Mystery|Drama",
        "An encounter unsettles a young man's life.",
        4,
        "Dark investigations",
    ),
    (
        "Persona",
        1966,
        "Ingmar Bergman",
        "Swedish",
        "SE",
        83,
        "Drama|Mystery",
        "Two women confront the instability of identity.",
        4.5,
        "Other realities",
    ),
    (
        "The Apartment",
        1960,
        "Billy Wilder",
        "English",
        "US",
        125,
        "Comedy|Romance",
        "An office clerk lends his apartment to executives.",
        4,
        "Intimate worlds",
    ),
    (
        "A Brighter Summer Day",
        1991,
        "Edward Yang",
        "Mandarin",
        "TW",
        237,
        "Drama|Crime",
        "Youth and violence unfold against a changing Taipei.",
        5,
        "Dark investigations",
    ),
    (
        "Cleo from 5 to 7",
        1962,
        "Agnès Varda",
        "French",
        "FR",
        90,
        "Drama",
        "A singer waits for medical results in Paris.",
        4,
        "Desert light",
    ),
    (
        "Tokyo Story",
        1953,
        "Yasujirō Ozu",
        "Japanese",
        "JP",
        136,
        "Drama",
        "An ageing couple visits their children in Tokyo.",
        4.5,
        "Intimate worlds",
    ),
    (
        "Moonlight",
        2016,
        "Barry Jenkins",
        "English",
        "US",
        111,
        "Drama",
        "A young man comes of age across three chapters.",
        4.5,
        "Intimate worlds",
    ),
    (
        "Solaris",
        1972,
        "Andrei Tarkovsky",
        "Russian",
        "SU",
        167,
        "Science Fiction|Drama",
        "A psychologist investigates a strange space station.",
        None,
        "Other realities",
    ),
    (
        "The Double Life of Véronique",
        1991,
        "Krzysztof Kieślowski",
        "French",
        "FR",
        98,
        "Fantasy|Drama",
        "Two women share a mysterious connection.",
        None,
        "Other realities",
    ),
    (
        "Beau Travail",
        1999,
        "Claire Denis",
        "French",
        "FR",
        92,
        "Drama",
        "A legionnaire recalls his time in Djibouti.",
        4,
        "Desert light",
    ),
    (
        "High and Low",
        1963,
        "Akira Kurosawa",
        "Japanese",
        "JP",
        143,
        "Crime|Thriller",
        "An industrialist faces a moral crisis.",
        5,
        "Dark investigations",
    ),
    (
        "Wings of Desire",
        1987,
        "Wim Wenders",
        "German",
        "DE",
        128,
        "Fantasy|Drama",
        "An angel observes the lives of Berliners.",
        4.5,
        "Desert light",
    ),
    (
        "A Separation",
        2011,
        "Asghar Farhadi",
        "Persian",
        "IR",
        123,
        "Drama",
        "A family's dilemma becomes a moral and legal tangle.",
        4.5,
        "Intimate worlds",
    ),
    (
        "The Handmaiden",
        2016,
        "Park Chan-wook",
        "Korean",
        "KR",
        145,
        "Thriller|Romance",
        "Deception and desire complicate an elaborate scheme.",
        4,
        "Dark investigations",
    ),
    (
        "Portrait of a Lady on Fire",
        2019,
        "Céline Sciamma",
        "French",
        "FR",
        122,
        "Romance|Drama",
        "A painter and her subject form a connection.",
        5,
        "Intimate worlds",
    ),
]
CENTERS = {
    "Desert light": (0.23, 0.71),
    "Intimate worlds": (0.32, 0.26),
    "Other realities": (0.73, 0.24),
    "Dark investigations": (0.76, 0.73),
}


def stable_id(row: dict) -> str:
    tmdb = str(row.get("tmdb_id", "") or "").strip()
    if re.fullmatch(r"\d+(\.0+)?", tmdb) and int(float(tmdb)) > 0:
        return f"tmdb-{int(float(tmdb))}"
    title = row.get("Name", row.get("title", ""))
    year = row.get("Year", row.get("year", ""))
    import hashlib
    from unicodedata import normalize

    key = f"{normalize('NFKC', str(title)).strip().casefold()}|{year}"
    return "film-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def number(value, low=None, high=None):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return (
        parsed
        if math.isfinite(parsed) and (low is None or parsed >= low) and (high is None or parsed <= high)
        else None
    )


def iso_date(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def parts(value):
    return [p.strip() for p in str(value or "").split("|") if p.strip()]


def whole_number(value, low=None, high=None):
    parsed = number(value, low, high)
    if parsed is None:
        return None
    return int(parsed) if parsed == int(parsed) else parsed


def language_name(value):
    code = str(value or "").strip()
    if not code:
        return None
    return LANGUAGE_NAMES.get(code.casefold(), code)


def poster_path(value):
    poster = str(value or "").strip()
    return poster if POSTER_RE.fullmatch(poster) else None


def letterboxd_url(value):
    text = str(value or "").strip()
    if text.startswith(("https://boxd.it/", "https://letterboxd.com/")):
        return text
    return None


def film_key(title, year):
    parsed = number(year, 1850, 2100)
    return (str(title or "").strip().casefold(), int(parsed) if parsed is not None else None)


def director_name(row):
    explicit = str(row.get("director") or "").strip()
    if explicit:
        return explicit
    people = parts(row.get("people_text"))
    return people[0] if people else None


def metadata_rank(row):
    return (number(row.get("vote_count")) or 0, number(row.get("popularity")) or 0)


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def demo_archive():
    films = []
    for i, (title, year, director, language, country, runtime, genres, synopsis, rating, cluster) in enumerate(
        DEMO_FILMS
    ):
        cx, cy = CENTERS[cluster]
        angle = i * 2.39996
        radius = 0.055 + (i % 5) * 0.018
        film_id = stable_id({"title": title, "year": year})
        watched = f"2026-{(i % 11) + 1:02d}-{(i * 7 % 27) + 1:02d}"
        films.append({
            "id": film_id,
            "title": title,
            "year": year,
            "director": director,
            "language": language,
            "countries": [country],
            "runtime": runtime,
            "genres": parts(genres),
            "synopsis": synopsis,
            "rating": rating,
            "viewings": [watched] + (["2024-06-12"] if i in (0, 1, 3) else []),
            "posterPath": None,
            "letterboxdUrl": None,
            "taste": {
                "x": round(cx + math.cos(angle) * radius, 4),
                "y": round(cy + math.sin(angle) * radius, 4),
                "cluster": cluster,
            },
            "prediction": None,
        })
    recommendations = [
        {
            "title": "The Spirit of the Beehive",
            "year": 1973,
            "director": "Víctor Erice",
            "score": 4.7,
            "reason": "Quiet observation and childhood memory.",
        },
        {
            "title": "Drive My Car",
            "year": 2021,
            "director": "Ryūsuke Hamaguchi",
            "score": 4.6,
            "reason": "Intimate character studies and unspoken grief.",
        },
        {
            "title": "Cure",
            "year": 1997,
            "director": "Kiyoshi Kurosawa",
            "score": 4.5,
            "reason": "Psychological mystery and atmospheric tension.",
        },
    ]
    return {
        "schemaVersion": SCHEMA_VERSION,
        "mode": "demo",
        "asOf": "2026-12-01",
        "films": films,
        "recommendations": recommendations,
    }


def attach_viewings(diary, film_by_id, name_index):
    for row in load_rows(diary):
        title = (row.get("Name") or "").strip()
        year = number(row.get("Year"), 1850, 2100)
        year = int(year) if year is not None else None
        if not title:
            continue
        key = (title.casefold(), year)
        identifier = name_index.get(key)
        if not identifier:
            identifier = stable_id({"title": title, "year": year})
            name_index[key] = identifier
            film_by_id[identifier] = {
                "id": identifier,
                "title": title,
                "year": year,
                "director": None,
                "language": None,
                "countries": [],
                "runtime": None,
                "genres": [],
                "synopsis": "",
                "rating": number(row.get("Rating"), 0.5, 5),
                "viewings": [],
                "posterPath": None,
                "letterboxdUrl": None,
                "prediction": None,
                "taste": None,
            }
        # Diary Date is the log date, not necessarily the actual watched date.
        watched = iso_date(row.get("Watched Date"))
        if watched:
            film_by_id[identifier]["viewings"].append(watched)


def export_personal(features, diary=None, predictions=None):
    rows = load_rows(features)
    film_by_id: dict[str, dict[str, Any]] = {}
    name_index: dict[tuple[str, int | None], str] = {}
    for row in rows:
        identifier = stable_id(row)
        title = (row.get("Name") or row.get("title_tmdb") or "").strip()
        if not title:
            continue
        year = number(row.get("Year"), 1850, 2100)
        year = int(year) if year is not None else None
        rating = number(row.get("Rating"), 0.5, 5)
        poster = row.get("poster_path", "")
        film_by_id[identifier] = {
            "id": identifier,
            "title": title,
            "year": year,
            "director": row.get("director") or None,
            "language": row.get("original_language") or None,
            "countries": parts(row.get("production_countries")),
            "runtime": number(row.get("runtime"), 1),
            "genres": parts(row.get("genres")),
            "synopsis": row.get("overview") or "",
            "rating": rating,
            "viewings": [],
            "posterPath": poster_path(poster),
            "letterboxdUrl": None,
            "prediction": None,
            "taste": None,
        }
        name_index[(title.casefold(), year)] = identifier
    if diary:
        attach_viewings(diary, film_by_id, name_index)
    if predictions:
        for row in load_rows(predictions):
            identifier = stable_id(row)
            if identifier in film_by_id:
                film_by_id[identifier]["prediction"] = number(row.get("pred"), 0.5, 5)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "mode": "personal",
        "asOf": date.today().isoformat(),
        "films": list(film_by_id.values()),
        "recommendations": [],
    }


def index_metadata(rows):
    by_key: dict[tuple[str, int | None], tuple[int, dict]] = {}
    for index, row in enumerate(rows):
        title = (row.get("Name") or row.get("title_tmdb") or "").strip()
        if not title:
            continue
        key = film_key(title, row.get("Year") or row.get("release_year_tmdb"))
        current = by_key.get(key)
        if current is None or metadata_rank(row) > metadata_rank(current[1]):
            by_key[key] = (index, row)
    return by_key


def blank_film(identifier, title, year):
    return {
        "id": identifier,
        "title": title,
        "year": year,
        "director": None,
        "language": None,
        "countries": [],
        "runtime": None,
        "genres": [],
        "synopsis": "",
        "rating": None,
        "viewings": [],
        "posterPath": None,
        "letterboxdUrl": None,
        "prediction": None,
        "taste": None,
    }


def apply_metadata(film, row):
    film["director"] = director_name(row)
    film["language"] = language_name(row.get("original_language") or row.get("language"))
    film["countries"] = parts(row.get("production_countries"))
    film["runtime"] = whole_number(row.get("runtime"), 1)
    film["genres"] = parts(row.get("genres"))
    film["synopsis"] = row.get("overview") or ""
    film["posterPath"] = poster_path(row.get("poster_path"))
    if film["year"] is None:
        film["year"] = whole_number(row.get("Year") or row.get("release_year_tmdb"), 1850, 2100)


def normalize_taste(points):
    if not points:
        return
    xs = [coords[0] for _, coords in points]
    ys = [coords[1] for _, coords in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max_x - min_x or 1
    span_y = max_y - min_y or 1
    for film, (x, y, cluster) in points:
        film["taste"] = {
            "x": round(0.06 + 0.88 * (x - min_x) / span_x, 4),
            "y": round(0.06 + 0.88 * (y - min_y) / span_y, 4),
            "cluster": cluster,
        }


def score_unwatched(data_root, watched_ids, watched_keys, limit=12):
    """Score catalogue films with the saved rating model and keep the top unwatched titles."""
    import sys

    src = Path(data_root) / "src"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))

    import joblib
    import pandas as pd

    from film_recommendations.embeddings import add_merged_text
    from film_recommendations.ml_fitting import create_transformed_features

    features_path = Path(data_root) / "outputs/universe_with_tmdb_features.csv"
    embeddings_path = Path(data_root) / "outputs/text_embeddings_universe.csv"
    model_path = Path(data_root) / "models/letterboxd_tmdb_rating_model.joblib"
    features = pd.read_csv(features_path)
    embeddings = pd.read_csv(embeddings_path)
    if len(features) != len(embeddings):
        msg = "Universe features and embeddings are misaligned"
        raise ValueError(msg)
    features = features.copy()
    features["Rating"] = pd.to_numeric(features.get("Rating"), errors="coerce").fillna(0.0)
    data, _ = create_transformed_features(features)
    data = pd.concat([data.reset_index(drop=True), embeddings.reset_index(drop=True)], axis=1)
    data = add_merged_text(data)
    pipe = joblib.load(model_path)
    predicted = pipe.predict(data.drop(columns=["Rating"]))
    ranked = []
    for row, score in zip(features.to_dict("records"), predicted, strict=True):
        identifier = stable_id(row)
        key = film_key(row.get("Name") or row.get("title_tmdb"), row.get("Year") or row.get("release_year_tmdb"))
        if identifier in watched_ids or key in watched_keys:
            continue
        clipped = min(5.0, max(0.5, float(score)))
        ranked.append((clipped, row))
    ranked.sort(key=lambda item: (-item[0], str(item[1].get("Name") or "")))
    recommendations = []
    seen = set()
    for score, row in ranked:
        title = (row.get("Name") or row.get("title_tmdb") or "").strip()
        year = whole_number(row.get("Year") or row.get("release_year_tmdb"), 1850, 2100)
        marker = (title.casefold(), year)
        if not title or marker in seen:
            continue
        seen.add(marker)
        genres = parts(row.get("genres"))
        reason = "Predicted from your rating history"
        if genres:
            reason += f". Catalogue genres: {', '.join(genres[:3])}."
        else:
            reason += "."
        recommendations.append({
            "title": title,
            "year": year,
            "director": director_name(row),
            "score": round(score, 2),
            "reason": reason,
        })
        if len(recommendations) == limit:
            break
    return recommendations


def load_prediction_index(path):
    predictions = {}
    if not path.exists():
        return predictions
    for row in load_rows(path):
        predicted = number(row.get("pred"), 0.5, 5)
        predictions[stable_id(row)] = predicted
        predictions[film_key(row.get("Name"), row.get("Year"))] = predicted
    return predictions


def load_metadata_index(root, universe_rows):
    metadata = index_metadata(universe_rows)
    for fallback in (
        root / "outputs/ratings_with_tmdb_features.csv",
        root / "outputs/watched_with_tmdb_features.csv",
    ):
        if fallback.exists():
            for key, item in index_metadata(load_rows(fallback)).items():
                metadata.setdefault(key, item)
    return metadata


def watched_film(row, ratings, metadata, predictions, universe_rows, umap_rows, watched_ids):
    title = (row.get("Name") or "").strip()
    year = whole_number(row.get("Year"), 1850, 2100)
    key = film_key(title, year)
    matched = metadata.get(key)
    meta_row = matched[1] if matched else None
    identifier = stable_id(meta_row or {"Name": title, "Year": year})
    if identifier in watched_ids:
        identifier = stable_id({"Name": title, "Year": year})
    film = blank_film(identifier, title, year)
    film["letterboxdUrl"] = letterboxd_url(row.get("Letterboxd URI"))
    rating_row = ratings.get(key)
    if rating_row:
        film["rating"] = number(rating_row.get("Rating"), 0.5, 5)
        film["letterboxdUrl"] = film["letterboxdUrl"] or letterboxd_url(rating_row.get("Letterboxd URI"))
    taste_point = None
    if meta_row:
        apply_metadata(film, meta_row)
        predicted = predictions.get(identifier)
        if predicted is None:
            predicted = predictions.get(key)
        film["prediction"] = round(predicted, 2) if predicted is not None else None
        if matched and matched[0] < len(umap_rows) and matched[1] is universe_rows[matched[0]]:
            coords = umap_rows[matched[0]]
            x = number(coords.get("um1"))
            y = number(coords.get("um2"))
            if x is not None and y is not None:
                cluster = film["genres"][0] if film["genres"] else "Unsorted"
                taste_point = (film, (x, y, cluster))
    return film, key, taste_point


def export_local(data_root, *, score=True):
    root = Path(data_root)
    watched = load_rows(root / "inputs/watched.csv")
    ratings = {film_key(row.get("Name"), row.get("Year")): row for row in load_rows(root / "inputs/ratings.csv")}
    universe_rows = load_rows(root / "outputs/universe_with_tmdb_features.csv")
    umap_rows = load_rows(root / "outputs/universe_umap_coords.csv")
    if len(universe_rows) != len(umap_rows):
        msg = "Universe features and taste coordinates are misaligned"
        raise ValueError(msg)
    metadata = load_metadata_index(root, universe_rows)
    predictions = load_prediction_index(root / "outputs/films_with_predictions.csv")

    films = []
    taste_points = []
    watched_ids = set()
    watched_keys = set()
    for row in watched:
        if not (row.get("Name") or "").strip():
            continue
        film, key, taste_point = watched_film(
            row, ratings, metadata, predictions, universe_rows, umap_rows, watched_ids
        )
        watched_ids.add(film["id"])
        watched_keys.add(key)
        if taste_point:
            taste_points.append(taste_point)
        films.append(film)

    diary_path = root / "inputs/diary.csv"
    if diary_path.exists():
        by_id = {film["id"]: film for film in films}
        by_key = {film_key(film["title"], film["year"]): film["id"] for film in films}
        attach_viewings(diary_path, by_id, by_key)
        films = list(by_id.values())

    normalize_taste(taste_points)
    films.sort(key=lambda film: (film["title"].casefold(), film["year"] or 0))
    recommendations = score_unwatched(root, watched_ids, watched_keys) if score else []
    return {
        "schemaVersion": SCHEMA_VERSION,
        "mode": "personal",
        "asOf": date.today().isoformat(),
        "films": films,
        "recommendations": recommendations,
    }


def validate(archive):
    if archive["schemaVersion"] != SCHEMA_VERSION or archive["mode"] not in {"demo", "personal"}:
        msg = "Invalid archive schema/mode"
        raise ValueError(msg)
    seen = set()
    for film in archive["films"]:
        if not film["title"] or not re.fullmatch(r"(tmdb-\d+|film-[a-f0-9]{16})", film["id"]) or film["id"] in seen:
            msg = "Invalid or duplicate film ID"
            raise ValueError(msg)
        seen.add(film["id"])
        if film["rating"] is not None and number(film["rating"], 0.5, 5) is None:
            msg = "Invalid rating"
            raise ValueError(msg)
        if any(iso_date(d) != d for d in film["viewings"]):
            msg = "Invalid viewing date"
            raise ValueError(msg)
    json.dumps(archive, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate the committed archive without rewriting it.")
    parser.add_argument(
        "--personal", action="store_true", help="Build an archive from local watched, rating, and diary files."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--skip-score", action="store_true", help="Leave recommendations empty.")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--diary", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--publish-personal", action="store_true", help="Confirm that selected personal fields can be published."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.demo or args.personal or args.features or args.publish_personal:
            parser.error("Check mode only validates the committed archive.")
        archive = json.loads((args.output or DEMO_PATH).read_text(encoding="utf-8"))
        validate(archive)
        print(f"Validated {len(archive['films'])} films ({archive['mode']}) in {args.output or DEMO_PATH}")
        return
    if args.demo:
        if args.features or args.diary or args.predictions or args.publish_personal or args.personal:
            parser.error("Demo mode cannot be combined with personal input.")
        archive, output = demo_archive(), args.output or DEMO_PATH
    elif args.personal and args.publish_personal:
        archive = export_local(args.data_root, score=not args.skip_score)
        output = args.output or LOCAL_PATH
    elif args.features and args.publish_personal:
        archive, output = export_personal(args.features, args.diary, args.predictions), args.output or LOCAL_PATH
    else:
        parser.error("Use --demo, --check, --personal --publish-personal, or --features FILE --publish-personal.")
    validate(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(archive, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"Exported {len(archive['films'])} films ({archive['mode']}) to {output}")


if __name__ == "__main__":
    main()
