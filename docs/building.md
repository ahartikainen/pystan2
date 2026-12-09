# Build and publish the documentation

The documentation is built separately from native Stan tests. MkDocs converts
Markdown to a searchable static HTML website; this does not execute inference,
install PyStan or require a C++ compiler. The native CI workflow separately runs
real inference tutorials and uploads their generated plots and tables.

## Choose the publishing branch

In the GitHub repository, open **Settings → Secrets and variables → Actions →
Variables**. Create a repository variable `DOCS_BRANCH` with the source branch
name, for example `restructure`. If the variable is absent, `restructure` is
used. The chosen branch must contain the documentation workflow and files.

In **Settings → Pages**, select **GitHub Actions** as the publishing source.
If the `github-pages` deployment environment restricts deployment branches,
allow the chosen branch in **Settings → Environments → github-pages**. For
safety, keep the deployment restriction aligned with `DOCS_BRANCH`. GitHub Pages
may expose the documentation publicly; review what is published first.

An optional repository variable `DOCS_SITE_URL` can contain the final canonical
site URL, for example `https://ahartikainen.github.io/pystan2/`. Set it to the
actual Pages URL if you want canonical URLs and a sitemap. Relative navigation
works even without it.

| Event | Build HTML | Publish Pages |
| --- | --- | --- |
| Push to selected branch | Yes | Yes |
| Push to another branch | No | No |
| Pull request | Yes | No |
| Manual run from selected branch | Yes | Yes |
| Manual run from another branch | Yes | No |

Use **Actions → Documentation → Run workflow** and the branch selector for
manual builds. GitHub only exposes manual dispatch if the workflow also exists
on the repository's default branch. Each built site is uploaded as a
`documentation-site` artifact, including preview builds. Publishing uses a
separate job with Pages-specific permissions and does not commit generated
files to the source branch or require a `gh-pages` branch. Changing the variable
alone does not initiate a build; push or manually run the chosen branch.

## Build locally

From the repository root, using Python 3.12 or newer:

```sh
python -m pip install -r requirements-docs.txt
python tools/stage_docs.py
python -m mkdocs build --strict
```

The site is written to `build/docs-site/`. To preview it:

```sh
python -m mkdocs serve
```

Open `http://127.0.0.1:8000/`. After modifying the original Markdown or linked
scripts, rerun the staging command; MkDocs watches the staged directory. The
build stages only the public guide, compatibility/validation records, example
sources and benchmark report, preserving repository-relative links and leaving
the original files untouched. Do not edit files under `build/docs-source/`.
