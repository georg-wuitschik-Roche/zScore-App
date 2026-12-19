# Z-Score Dashboard

- Run `npm --prefix frontend run check:fast` from the root after a locked install
  (`npm --prefix frontend ci` in a clean checkout). Use `npm --prefix frontend test -- uploadPrivacy`
  for a focused example. Run lint and the production build separately before release.
- `frontend/src/data/` owns ingestion, analytics and filtering. State lives in
  `stores/` under the same source root. Preserve the upload privacy contract in
  README.md across URL, analytics, restore, failure and combined-data paths.
- Use synthetic uploads. Keep private CSVs, local environments and paper drafts
  out of changes. The build generates `dist/data/versions.json` and must leave
  the public source manifest intact. Dataset versioning is a separate step.
- A push to main publishes Pages. Keep routine verification local. See
  `.claude/skills/git/SKILL.md` for branch and commit conventions.
