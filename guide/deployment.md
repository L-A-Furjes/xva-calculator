# Run, verify and roll back

The [public xVA 2.1 demo](https://xva-calculator.streamlit.app/) runs on Streamlit Community Cloud from `main` in [L-A-Furjes/xva-calculator](https://github.com/L-A-Furjes/xva-calculator). The entry point is `xva_app/app.py`. The release check on 16 December 2026 confirmed Python 3.13 and Streamlit 1.68.0 on Linux. Use this guide to run the application locally, update the existing deployment or recover a previous release.

## Local installation

Run commands from the project root. Use a fresh CPython 3.11, 3.12 or 3.13 environment. The pinned scientific stack requires Python 3.11 or later. These shell examples use macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -I -c "import xva_core.engine, xva_app.views"
streamlit run xva_app/app.py
```

Open [localhost on port 8501](http://localhost:8501). The app starts headless, so a separate window may not open. Stop it with Ctrl+C. On Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`. The standard install builds a wheel from this checkout. Repeat `python -m pip install -r requirements.txt` after modifying the package.

### Check the environment independently

Run `python -I -c "import xva_core.engine, xva_app.views"` before launching. This checks package discovery without resolving imports through the current working directory. Running a test suite from the source directory can mask a missing installation.

During active development, `python -m pip install -e ".[ui,dev,benchmark]"` is optional. On one macOS installation the editable package stopped loading after its `.pth` file was marked hidden. CPython reported `Skipping hidden .pth file` in verbose mode. If an editable install fails the isolated check, restore a standard install in the same environment and test it again.

```sh
python -m pip install --force-reinstall --no-deps .
python -m pip check
python -I -c "import xva_core.engine, xva_app.views"
streamlit run xva_app/app.py
```

This repair assumes that the runtime dependencies have already been installed. For a fresh environment use the full installation above.

The Streamlit entry point locates the checkout from its own file. This keeps both the pricing engine and the interface on the deployed revision after a source-only update, even if an earlier wheel remains installed. When the files change under a running process, the next run drops the loaded modules and cached results and imports the new ones. An open session restarts from the demo portfolio. A change of dependencies or of `.streamlit/config.toml` still needs a reboot. Reinstall the package after a pull before running standalone scripts or notebooks. When dependencies change, update the runtime pins and verify a clean installation.

[requirements.txt](../requirements.txt) installs the local project with UI support and pins the direct runtime libraries. [pyproject.toml](../pyproject.toml) defines package metadata, version bounds, static assets and separate test and browser extras. There is no QuantLib, browser or Excel installation requirement at runtime. Runtime pins do not freeze every transitive wheel.

Streamlit reads [.streamlit/config.toml](../.streamlit/config.toml) relative to the project root. Local font files are served from `xva_app/static`. Only publishable assets belong in that directory. The [configuration reference](https://docs.streamlit.io/develop/api-reference/configuration/config.toml) and [release notes](https://docs.streamlit.io/develop/quick-reference/release-notes) are the upgrade references for the pinned Streamlit version.

## Private snapshot on a trusted machine

The hosted demo is synthetic only. Portfolio uploads, replay files, market tables, private snapshots and user histories require an explicit local opt-in. Keep source files outside the repository. Start a **separate local process** on loopback. The public configuration contains neither a file path nor credentials.

```sh
XVA_LOCAL_MARKET=1 streamlit run xva_app/app.py --server.address=127.0.0.1 --server.port=8502
```

Open [the private local session](http://127.0.0.1:8502), then **Market data → Data & import → Local Market Snapshot**. Select the workbook, check whether to keep name-specific CDS shifts, and choose **Validate and apply**. Read the quality breakdown and calibration status before pricing. The server requires both an explicit opt-in and a loopback listener. A browser cannot supply an arbitrary server path.

To start with a preselected file instead, define a path in the current terminal only. Quote paths containing spaces. The opening book remains synthetic until the user applies the snapshot.

```sh
XVA_SNAPSHOT_PATH="$HOME/Market Data/approved.xlsx" streamlit run xva_app/app.py --server.address=127.0.0.1 --server.port=8502
```

Substitute the approved local workbook path for the example. For a graphical file chooser use the first command and select the workbook in the app.

To end the analysis, choose **Synthetic Demo → Reset synthetic demo**, close the tab and stop the process. Do not expose the private process with a proxy, tunnel, port forward or shared host. Loopback is a deployment guard, with no user authentication or encryption layer. Anyone with access to the local process might use a configured file.

* [Market formats](market.md) describe units, quality flags and the `Export` worksheet. A source change retains the book's fixed contractual terms and reinterprets remaining maturities at the new date. There is no automatic ageing through past reset dates.
* The app disables reports and position downloads on imported markets or applied user histories. The default process exposes no file upload controls. Enter fictional trade terms only in the public demo. The local process handles uploaded files on the machine that runs Streamlit. A portfolio on a synthetic market still contains its own trade and name details.
* Reject publication of raw quotations, local screenshots, personal documents, configuration files and derived results. Ignore rules reduce accidents. They do not remove previously tracked content or rewrite history. Review both the future release tree and the intended public history.

## Pre-release checks

1. Record the deployed URL, repository owner and name, deployed branch, entry point, Python version, visibility, domain settings and last known working commit. Store any existing deployment secrets privately. The demo itself requires none.
2. Run [the validation commands](validation.md) from an isolated checkout of the candidate. Confirm that `python examples/run_demo.py --solve` works without a workbook. Check the Overview, solve the ticket, import a synthetic portfolio and inspect both reports. Run `python examples/check_browser.py --exercise` for an automated loopback rehearsal.
3. Review `git status --short --branch`, `git diff --stat`, `git diff --cached --stat` and `git ls-files`. Inspect the proposed diff against the last working revision. Check the fonts, English documentation, image contents, configuration and ignored files. Keep backup bundles and interview material out of the release.
4. Save the last known working revision separately before release. The following example makes a private bundle of the local `main` branch. Choose the actual deployed ref if different. Keep this archive outside the public directory.

```sh
git rev-parse main
git bundle create "../xva-before-release.bundle" main
git bundle verify "../xva-before-release.bundle"
```

[The workflow](../.github/workflows/ci.yml) installs the UI, checks the package, tests three Python versions with branch coverage and exercises Chromium on 3.11. It has read-only content permissions. It has no deployment or credential step. A workflow file passing local checks does not imply a green hosted run.

## Keeping the CV link

Check the [Community Cloud workspace](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and [current subdomain](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-settings) **before changing any coordinates**. The target is an in-place update with the existing app, branch, URL and entry point. Do not assume which branch is deployed from the repository's default branch alone.

After explicit release approval, review the candidate through the normal branch and pull request process. Confirm hosted checks, then promote the reviewed commit to the branch already watched by the app. This may immediately trigger a rebuild. Follow build logs and verify that the root [dependency file](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) was used. Leave `XVA_LOCAL_MARKET` and `XVA_SNAPSHOT_PATH` unset. Never configure a private workbook as a Cloud secret or static file.

**Python version is a separate decision.** Streamlit's [Python upgrade procedure](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python) requires recreating the app to change Python. If the running interpreter is incompatible, stop before promotion, test a compatible deployment plan and obtain approval for any recreation. Reclaiming a released subdomain is not guaranteed. Avoid deleting the original app solely to update dependencies.

In a signed-out browser, test the exact link printed on the CV. Confirm the synthetic source, correct signed totals within display precision, navigation, local font loading, mobile layout and PDF/Excel downloads. Verify that the private snapshot mode is disabled. Observe the first run after sleep as well as a warm run.

## Recovery

**Local comparison.** Keep the current checkout intact. To inspect tracked files from the original audit revision in a new directory, run the following from the repository with its Git history. A source ZIP does not carry Git objects.

```sh
mkdir "../xva-reference-8fdf841"
git archive 8fdf841 | tar -xf - -C "../xva-reference-8fdf841"
```

Choose a fresh destination. Install that revision's own dependencies in a separate environment. Untracked and ignored material survives only in a separate filesystem backup. An archive of tracked files cannot recover it.

**After an approved release.** If the hosted app fails, collect the failing revision and build log, compare runtime versions and verify the last working commit. For a single squash commit, prepare a normal `git revert` of that release on a review branch. For a merge commit, identify the production parent explicitly before using `git revert -m 1`. Check the complete inverse diff and run the previous version's smoke tests. Promote the reviewed revert to the same deployment branch through the authorised release process. Retain the application and its URL. Recheck the public link and synthetic case. A reboot alone does not roll back code, dependencies or an interpreter change.

Never restore a private filesystem backup into a public release tree. If potentially sensitive material is discovered, stop promotion and assess its distribution separately before proceeding.
