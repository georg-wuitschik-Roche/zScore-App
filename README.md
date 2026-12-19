# Z-Score Dashboard

Interactive dashboard for analyzing z-score data from high-throughput chemical reaction screening experiments (HTE).

Built for Roche Pharma R&D (Team RoSL) to explore reaction conditions across 66,000+ experiments and 42 reaction types.

## Quick Start

```bash
cd frontend
npm ci
npm run dev        # → http://localhost:5173
```

## Features

- **Boxplot analysis** — z-Score distributions by catalyst, solvent, base, ligand, etc., with ELN density coloring
- **Heatmap view** — Median z-Score pivots across two reagent dimensions
- **Statistics table** — Descriptive statistics (count, mean, std, quartiles) per category
- **10-step filter chain** — Reaction types, functional groups, CuI exclusion, scale-up removal, deduplication, top-N, min ELN, max components
- **Client-side filtering** — All 67K rows filtered in <50ms, no server needed
- **Parquet data format** — 0.5MB payload (30x smaller than CSV)
- **URL deep linking** — Share filter selections for the built-in datasets
- **CSV upload** — Bring your own dataset with validation
- **PNG/CSV export** — Download filtered data or plot images
- **Interactive tutorial** — 11-step guided walkthrough
- **Presentation mode** — Scaled-up fonts for projectors

## Usage measurement and local files

The published dashboard sends a limited set of events to self-hosted Umami.
Development builds and other origins do not report. The browser creates a random
local identifier to estimate repeat usage. The `analysis` event marks the first
successful plot or populated statistics view outside the tutorial, and can fire
again after 30 minutes without a render. Count distinct browsers for this event
to estimate active users. Reloads, shared devices, blockers and cleared storage
affect these estimates.

Events cover views, controls, selections from the published datasets, tutorial
progress, export formats, upload actions, slow operations and fixed error codes.
Umami uses connection details for approximate location and device statistics.
Only recognized referring domains are reported. No recording, actual page URL,
exception text, stack trace or DOM content is collected.

CSV parsing, storage and exports run in the browser. Selecting or restoring a file
disables filter values in analytics and links for the rest of that page's lifetime,
including combined mode and failed uploads. Only the control names and general
usage categories remain available. Remove the saved file and reload to restore
public dataset links. If storage is unavailable, clearing site data may be needed.
When publishing new built-in datasets, regenerate the collector's allowed choices.

## CSV Upload Format

Settings → Data → **Upload Dataset** accepts your own screening data. The ⓘ button next
to it shows this reference in the app and offers a downloadable template CSV.

### Required columns

| Column | Contents |
|---|---|
| `ELN_ID` | Experiment notebook identifier |
| `PLATENUMBER` | Plate number within the experiment |
| `Coordinate` | Well coordinate, e.g. `A1` |
| `AREA_TOTAL_REDUCED` | Total reduced peak area (numeric) |
| `Base` | Base used in the reaction |
| `Catalyst` | Catalyst used in the reaction |
| `Solvent` | Primary solvent |
| `Ligand` | Ligand used in the reaction |
| `Reaction Type` | Reaction class, e.g. `Buchwald-Hartwig amination` |
| `FG A` | Functional group on the first coupling partner |
| `FG B` | Functional group on the second coupling partner |
| `z-Score` | Normalised performance score (numeric) |

Upload is rejected with a list of the missing names if any of these are absent.

### Optional columns

`Additive`, `Coupling Reagent` and `Secondary Solvent` are used for grouping and
deduplication when present. Leave them empty or omit the columns entirely.
Any further columns are carried through untouched and ignored by the filter chain.

### Format rules

- Comma, semicolon and tab delimiters are auto-detected (PapaParse).
- `z-Score` must contain numeric values in at least some rows, otherwise the upload
  is rejected. A decimal comma (`1,42`) is normalised to a period.
- Empty strings and `NaN` become `null` for categorical columns.
- Maximum file size is 50 MB.

### Replace vs. combine

After a valid upload you choose how the data is used:

- **My data** (`replace`) — the dashboard shows only your rows.
- **Combined** (`combine`) — your rows are appended to the built-in dataset, with
  `upload_` prefixed onto each `ELN_ID` to avoid collisions.

The upload is kept in `localStorage`, so it survives a page reload until you remove it.

## Deployment

Live at **https://georg-wuitschik-Roche.github.io/zScore-App/**

Every push to `main` triggers [`.github/workflows/pages.yml`](.github/workflows/pages.yml),
which builds `frontend/` and publishes `frontend/dist` to GitHub Pages. The workflow can
also be run manually from the Actions tab.

Because it's a project page, the app is served from a sub-path — `base` is set to
`/zScore-App/` in `vite.config.ts`, and runtime paths into `public/` are resolved through
`publicUrl()` in `src/data/paths.ts`.

The build does no data generation. Datasets must be committed as `.parquet` +
matching `-dropdown-index.json` files under `frontend/public/data/`; use
`python scripts/version_dataset.py` to add one.

## Tech Stack

React 19, TypeScript, Vite, Plotly.js, Zustand, React Router, hyparquet

## Testing

```bash
cd frontend
npm run check:fast       # TypeScript projects and all Vitest suites
npm test -- uploadPrivacy  # one focused suite
npm run lint
```

The tests cover the filter chain, shipped datasets, golden fixtures, upload
privacy, analytics, URL state and plot export. Use `npm run typecheck` to
check both referenced TypeScript projects. The root tsconfig lists no source
files of its own. Pull requests run lint, the fast check and production build
without a deployment job.

> Ahlbrecht, J.; Lutz, M. D. R.; Jost, V.; Farber, M.; Brase, S.; Wuitschik, G.
> *Which Reaction Conditions Work on Drug-Like Molecules? Lessons from 66,000 High-Throughput Experiments.*
> ACS Cent. Sci. **2026**, 12 (2), 222-232.
> [DOI: 10.1021/acscentsci.5c02031](https://doi.org/10.1021/acscentsci.5c02031)

## License

[GPL-3.0](LICENSE)
