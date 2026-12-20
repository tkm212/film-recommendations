# The Screening Room — V1

Static-first personal cinema archive, in parallel with the existing Python/Dash application.

## Run locally

From the repository root:

```sh
cd website
npm ci
npm run dev
```

Visit the URL shown by Astro. The committed archive is a personal snapshot built from the local watched list, ratings, diary, TMDB metadata, taste-map coordinates, and rating-model scores. Cards without poster paths use original CSS typography.

If `website/src/data/archive.local.json` is present, Astro prefers that file over the committed snapshot.

## Build and verify

```sh
npm test
npm run build
npm run preview
```

The built site is in `dist/`. Set `SITE_BASE=/your-project/` for project-subpath hosting. The CI workflow validates the committed archive, builds the website, and uploads a downloadable artifact without deploying over the existing MkDocs site.

## Rebuild the personal snapshot

From the repository root, after the cached TMDB tables, taste-map coordinates, embeddings, and saved model are present:

```sh
python scripts/export_site.py --personal --publish-personal \
  --data-root . \
  --output website/src/data/archive.json
```

The export reads `inputs/watched.csv`, `inputs/ratings.csv`, and `inputs/diary.csv`, then joins TMDB fields from the universe feature table. Ratings come from the ratings export. Viewing dates come from diary watched dates. Taste coordinates come from the universe projection. Recommendations are the highest model scores among catalogue films outside the watched list.

Review the snapshot before publishing. A static build exposes the selected public fields to visitors. The export never includes raw CSVs, API keys, private notes, or model binaries.

A smaller opt-in export is still available:

```sh
python scripts/export_site.py --features outputs/watched_with_tmdb_features.csv \
  --diary inputs/diary.csv \
  --predictions outputs/films_with_predictions.csv \
  --publish-personal
```

That command writes `website/src/data/archive.local.json`, which Git ignores.

Film IDs are derived from TMDB ID when available, otherwise a canonical title/year hash. When two catalogue rows share a title and year, the export keeps the row with more TMDB votes.

## Design and architecture decisions

- Astro static output, TypeScript-capable components, CSS, and small vanilla JS interactions. No running Python or JavaScript server is required for a deployed snapshot.
- Library filters update the URL. Film routes are generated at build time. Atlas points support mouse, touch and keyboard selection.
- Atlas neighbours are distances in the displayed map.
- Discover scores are saved model predictions for unwatched catalogue films.
- Python data export runs independently of Dash. Schema version 1 is validated before writing.
- Existing docs site is untouched. Hosting/publishing requires a separate configured target.
