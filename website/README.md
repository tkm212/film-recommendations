# The Screening Room — V1

Static-first personal cinema archive, in parallel with the existing Python/Dash application.

## Run locally

From the repository root:

```sh
python scripts/export_site.py --demo
cd website
npm ci
npm run dev
```

Visit the URL shown by Astro. The committed archive is a deterministic, synthetic dataset of 24 real film titles with fictional viewing dates, ratings, illustrative coordinates and recommendations. No private Letterboxd data or API key is needed. Cards without poster paths use original CSS typography; they are not official film poster art.

## Build and verify

```sh
npm test
npm run build
npm run preview
```

The built site is in `dist/`. Set `SITE_BASE=/your-project/` for project-subpath hosting. The CI workflow builds the website as a downloadable artifact without deploying over the existing MkDocs site.

## Connect your actual data (explicit opt-in)

From the repository root, after producing the cached TMDB feature table using the existing pipeline:

```sh
python scripts/export_site.py --features outputs/watched_with_tmdb_features.csv \
  --diary inputs/diary.csv \
  --predictions outputs/films_with_predictions.csv \
  --publish-personal
```

The default personal export is `website/src/data/archive.local.json`, which is ignored by Git. Astro will prefer that snapshot when present. Review exactly what you are publishing before deploying; a static build exposes all selected public fields to visitors. Remove that file to return to demo mode. The export preserves diary events and records unmatched diary films without metadata; it never includes raw CSVs, API keys, private notes, or model binaries. It deliberately does not equate ratings dates with viewing dates. Personal recommendations and coordinates are unavailable until proper ID-keyed exports from the modelling pipeline are built.

Film IDs are derived from TMDB ID when available, otherwise a canonical title/year hash. Structured director is optional; upstream extraction currently supplies mixed director/cast text.

## Design and architecture decisions

- Astro static output, TypeScript-capable components, CSS, and small vanilla JS interactions. No running Python or JavaScript server is required for a deployed snapshot.
- Library filters update the URL. Film routes are generated at build time. Atlas points support mouse, touch and keyboard selection.
- Demo neighbourhoods are illustrative; proximity is calculated from plotted coordinates, not original semantic vectors.
- Discover scores are placeholders; no live model is implied.
- Python data export runs independently of Dash. Schema version 1 is validated before writing.
- Existing docs site is untouched. Hosting/publishing requires a separate configured target.
- Next: add complete watched export reconciliation, stable ID/content-hash embedding caching, actual projections, genuine unwatched candidate scoring, curated collections, and approved TMDB logo/imagery attribution before personal publication.
