# Blog

Source of the blog at **[sakshaymahna.github.io/humanoid-manipulation-lab](https://sakshaymahna.github.io/humanoid-manipulation-lab/)**.
Jekyll with the [Minimal Mistakes](https://github.com/mmistakes/minimal-mistakes) theme (dark skin), published by
GitHub Pages from the root of this `docs` branch. The code is on
[`main`](https://github.com/SakshayMahna/humanoid-manipulation-lab/tree/main). The two branches share no history, so
the images here do not add to the size of `main`.

| Path | Contents |
|---|---|
| `_posts/` | One Markdown file per post |
| [`_config.yml`](_config.yml) | Site settings and theme |
| [`_includes/head/custom.html`](_includes/head/custom.html) | MathJax and the heading font |
| [`assets/css/main.scss`](assets/css/main.scss) | Theme overrides (centred images and tables, heading font) |
| [`assets/images/week-N/`](assets/images/) | Images, GIFs and the banner for each post |
| [`_scripts/`](_scripts/) | Scripts that record those images |

The scripts use the code from `main`, so check this branch out as `docs/` inside a clone of `main` and run them from
there, e.g. `uv run python docs/_scripts/week1_assets.py`. Commit only final images and keep GIFs to about 1 MB.

Post URLs come from the file name (`permalink: /blog/:title/`), so name new posts after their title, e.g.
`2026-12-26-one-hand-pick-and-place.md`.

## Posts

| Week | Post |
|---|---|
| 1 | [One-Hand Pick and Place](https://sakshaymahna.github.io/humanoid-manipulation-lab/blog/one-hand-pick-and-place/) |
