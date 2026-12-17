# Releasing hap1-watermark

Releases are published to PyPI by `.github/workflows/release.yml` when a version tag is pushed. Publishing uses PyPI **trusted publishing**: PyPI accepts uploads only from this repository's release workflow, verified by GitHub's OIDC token, and no API token is stored anywhere.

## One-time setup

1. **PyPI.** A PyPI account that will own the project adds a *pending trusted publisher* (Account → Publishing → "Add a new pending publisher"):
   - PyPI project name: `hap1-watermark`
   - Owner: the GitHub org that hosts the publishing repository
   - Repository name: that repository's name
   - Workflow name: `release.yml`
   - Environment name: `pypi`

   The first successful run creates the project on PyPI. Add a second owner on PyPI afterwards so the project isn't tied to one account.

2. **GitHub environment.** In the repository, create an environment named `pypi` (Settings → Environments):
   - **Required reviewers:** the code owners (`alexey908`, `sardaniksd`). Every publish then waits for a human approval.
   - **Deployment branches and tags:** selected tags only, pattern `v*`.

3. **Protect release tags** (recommended). Add a tag ruleset for `v*` that restricts creating, updating and deleting those tags to the code owners.

## Cutting a release

1. Open a PR that bumps `version` in `pyproject.toml` (and updates the changelog, if any). Merge it after review.
2. Tag the merge commit on `main` and push the tag:

       git switch main && git pull
       git tag -a v0.1.0 -m "hap1-watermark 0.1.0"
       git push origin v0.1.0

3. The workflow runs the tests (Python 3.10 and 3.13), checks that the tag matches `project.version`, builds the sdist and wheel, and checks them with `twine check --strict`. It then waits for an approval on the `pypi` environment and publishes with build attestations.

A released version can never be re-uploaded. A failed or bad release needs a new version number.
