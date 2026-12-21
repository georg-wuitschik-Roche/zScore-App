# Z-Score Dashboard

- Run `npm --prefix frontend run check:fast` from the root after a locked install
  (`npm --prefix frontend ci` in a clean checkout). Use `npm --prefix frontend test -- uploadPrivacy`
  for a focused example. Run lint and the production build separately before release.
- For UI, upload or analytics changes run `./scripts/check-browser` from the root.
  It tests a temporary production build with synthetic input and an offline
  collector. After installing the locked packages, run
  `./frontend/node_modules/.bin/playwright install chromium --only-shell` once
  or set `CHECK_CHROMIUM_PATH` to a trusted Chromium binary. A blocked browser
  run leaves the interaction unverified.
- `frontend/src/data/` owns ingestion, analytics and filtering. State lives in
  `stores/` under the same source root. Preserve the upload privacy contract in
  README.md across URL, analytics, restore, failure and combined-data paths.
- Use synthetic uploads. Keep private CSVs, local environments and paper drafts
  out of changes. The build generates `dist/data/versions.json` and must leave
  the public source manifest intact. Dataset versioning is a separate step.
- A push to main publishes Pages. Keep routine verification local. See
  `.claude/skills/git/SKILL.md` for branch and commit conventions.
