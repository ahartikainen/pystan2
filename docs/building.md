# Build and publish the documentation

The documentation is built separately from native Stan tests. MkDocs converts
Markdown to a searchable static HTML website using Material for MkDocs; this does not execute inference,
install PyStan or require a C++ compiler. The native CI workflow separately runs
real inference tutorials and uploads their generated plots and tables.

## Build, inspect, then publish manually

In **Settings → Pages**, select **GitHub Actions** as the publishing source.
No custom secrets or repository variables are needed. GitHub provides the
workflow's temporary token automatically. If the `github-pages` deployment
environment restricts branches, allow the branches you intend to publish from.
Only publish documentation you intend to make accessible through Pages.

Open **Actions → Documentation → Run workflow**, select the source branch
(for example `update/restucture2`), and optionally enable the executed tutorial
outputs. Leave `publish` unchecked for the first build. Download the HTML artifact and inspect the site; after CI and documentation checks pass, dispatch again on the same commit with `publish` checked. The selected commit is checked out for both the examples and HTML
build. A successful deployment replaces the currently published site.
Ordinary pushes, pull requests and tags do not trigger this workflow.
A manual run on a tag builds an artifact but does not deploy Pages.

GitHub requires the workflow file to exist on the default branch (`develop`)
before exposing manual dispatch. Copy just `.github/workflows/docs.yml` to
that branch once if the button is missing; the other documentation and source
files only need to exist on the selected build branch. You need not change
the default branch or merge the modernization into it.

The equivalent command, after manual dispatch is enabled, is:

```sh
gh workflow run docs.yml --repo ahartikainen/pystan2 --ref update/restucture2 -f publish=false
# After inspection and successful tests:
gh workflow run docs.yml --repo ahartikainen/pystan2 --ref update/restucture2 -f publish=true
```

Each build uploads a `documentation-site` HTML artifact. Re-running an older
run uses its original commit, not the current branch tip; dispatch a new run
for the latest revision. No `gh-pages` branch is required.

## Identify the documentation revision

Every built page has a source-revision footer. The [build information](build-info.md)
page records the full checked-out Git commit, source ref, UTC staging time,
working-tree status, and (in Actions) a link to the exact workflow run. A
machine-readable `build-info.json` is included at the site root. CI refuses mismatched checkout and event SHAs. Local dirty trees are marked, and source archives
without Git metadata explicitly report an unknown revision. This describes the
documentation source, not a claim that every example or native test ran.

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
sources, benchmark report and explicitly selected static theme assets.
`docs-home.md` supplies the website homepage; the GitHub `README.md` stays
separate. Do not edit files under `build/docs-source/`.

## Customize the appearance

- Edit `docs-home.md` for the landing page and tutorial cards.
- Edit `docs/assets/stylesheets/pystan.css` for the responsive layout and light/dark colors.
- Edit `docs/assets/brand/pystan-mark.svg` for the site mark and favicon.
- Edit `mkdocs.yml` for navigation, search and theme settings.

The header palette switch cycles through System, Light, Dark, Night and a Stan-inspired red/white theme. The theme uses system fonts, local assets, and the browser's light/dark preference by default. No external font or script service is required. Publishing is manual, using the Actions branch selector.

Material for MkDocs is pinned as a documentation-only dependency. Its upstream
maintenance is scheduled to end in May 2027; evaluate its successor separately
when planning future documentation upgrades.


The build generates a Python signature index from the source AST and stages
output-free downloadable notebooks. It still requires no native extension by
default. On manual dispatch, select `include_example_outputs` to run actual
Stan tutorials before generating the HTML. The results page embeds their
plots and links the numerical tables. This is intentionally opt-in because
native compilation is much slower than building HTML.

Manual tag builds generate HTML artifacts for the exact tagged commit, without
publishing over the selected branch. A hosted version-switcher is not yet
configured.
