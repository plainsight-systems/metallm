# Public website

Source for the GitHub Pages project site. `content/` holds explanatory prose and
`public/` holds static assets. This is separate from `apps/web/`, the local harness UI.

The manual Pages workflow publishes `site/public/` and requires an `index.html`
entry point. See `.github/workflows/pages.yml` for the publishing configuration.
