# Python packaging and PyPI release

[Documentation](README.md) / 5.5 Releases

The [Python package release workflow](../.github/workflows/release.yml) builds
two mutually exclusive distributions at the same calendar version.
`calc-flow-python` is the portable default. `calc-flow-python-v3` is the opt-in
for x86-64-v3 processors when published. Both provide the same `calc_flow` import
package.

Install exactly one distribution in a clean environment with
`pip install calc-flow-python` or `pip install calc-flow-python-v3`. Do not
install both or install one over the other. Importing `calc_flow` when both
distributions are installed raises an `ImportError` instead of silently using
overwritten files. The v3 distribution requires x86-64-v3 CPU support, including
AVX2; there is no import-time native-module selection. See
[installation](getting-started.md#install-published-packages) for the package
commands and supported platforms.

## Version and artifacts

Use the user’s request date as the calendar version `YYYY.M.D`, without zero
padding. Keep the workspace crate, both Python distributions, native dependency
constraints, and `calc_flow.__version__` aligned. The tag must be annotated,
named `calc-flow-python-v<version>`, and point to the
[frozen release candidate](release-snapshot.md). The
version must not already exist on PyPI. Release tags must keep this exact
unpadded numeric shape: the scheduled benchmark suite anchors its baseline on
the newest reachable `calc-flow-python-v*` tag, and a tag deviating from that
shape fails the scheduled gate closed.

The portable artifacts are built on each manual or tagged release
run:

| Package               | Artifacts                                      | PyPI upload            |
|-----------------------|------------------------------------------------|------------------------|
| `calc-flow-python`    | Ten abi3 wheels and one source distribution    | Tagged runs            |
| `calc-flow-python-v3` | Eighteen abi3 wheels; no source distribution   | Tagged runs by default |

The portable distribution covers five platform targets: Linux x86-64 and
AArch64, macOS x86-64 and ARM64, and Windows AMD64. The v3 distribution covers
only the three x86-64 targets: Linux x86-64, macOS x86-64, and Windows AMD64.
There are no v3 AArch64 wheels and no v3 source distribution.

The portable distribution publishes one `cp39-abi3` wheel and one
`cp313-abi3` wheel for each target. Python 3.9–3.12 install the
`cp39-abi3` wheel. Python 3.13–3.14 prefer `cp313-abi3` for the same
platform. The portable source distribution builds against the installing
interpreter.

V3 builds use the same two abi3 tiers per target and use `wheel tags` to
produce wheels with explicit `cp39`, `cp310`, `cp311`, `cp312`, `cp313`,
and `cp314` tags. The generated wheels carry the matching WHEEL metadata
and RECORD.

Only v3 wheel jobs set `RUSTFLAGS=-C target-cpu=x86-64-v3`. Portable x86-64 and
AArch64 build settings remain unchanged. Every portable or v3 wheel contains the
`calc_flow` package, exactly one `calc_flow._native` abi3 module, metadata/SBOM,
and license, with no second native module or runtime selector.

The core artifact verifier requires all ten versioned wheels and one
versioned source distribution from the same workflow run. The v3 verifier
separately requires all eighteen v3 wheels and rejects a v3 source distribution
or any other extra artifact. Both verifiers check wheel platforms, ABI, Python
and distribution metadata, and contents, then record separate artifact-hash
manifests. The core verifier also checks the source distribution's contents.
V3 verification disassembles every Linux v3 wheel and requires vector
instructions in at least one designated P2/P4 numeric loop.

## Python dependency metadata

`[project.dependencies]` in `pyproject.toml` supplies each wheel's runtime
`Requires-Dist` metadata. CPython 3.9–3.11 supports PyArrow 12.0.1.
For an environment using PyArrow 12.0.1, install it with
`numpy>=1.26.4,<2` to match the NumPy ABI used by those wheels.
NumPy extras permit NumPy 2 on these interpreters with compatible PyArrow
versions. CPython 3.12+ requires PyArrow 24.x and uses NumPy 2.0 or later
when an extra requests NumPy. JAX remains optional. Maturin is a build
requirement, and native project-document validation runs without Pydantic.

On affected PyArrow releases, importing `calc_flow` applies Apache's
`pyarrow-hotfix` for CVE-2023-47248. Import Calc Flow before using those
PyArrow releases to read untrusted IPC, Feather, or Parquet files. Calc
Flow's file connectors and checkpoint readers use Rust. The optional
Python DataFusion 55 benchmark comparator requires PyArrow 16 or later.
The Polars 2.2 benchmark comparator requires Python 3.11 or later.

After changing these declarations, regenerate `benchmarks/requirements.lock`
with the workflow's compile command and review the separately maintained
`benchmarks/risingwave/requirements.lock` support environment. The local root
`uv.lock` is ignored by Git and is not a release artifact.

## Workflow

The workflow:

1. Checks the package version and frozen snapshot. A release push also
   verifies the annotated tag and confirms the core PyPI version is unused.
2. Builds ten portable wheels and one portable source distribution. When
   selected, v3 builds six native wheels and generates eighteen wheel files
   with explicit interpreter and platform tags.
3. Installs the corresponding portable Linux abi3 wheel on each of Python
   3.9–3.14 and runs the selected package unit tests. Python 3.9 also runs the
   optional JAX array unit test. For v3 runs, a separate clean-install smoke
   test imports the v3 Linux CPython 3.13 wheel.
4. Verifies the eleven core artifacts and, when selected, eighteen v3 artifacts
   in separate jobs, saves their hash manifests, and inspects the Linux v3
   wheels for the required numeric vector instructions.
5. On a pushed release tag only, publishes the distributions through independent
   jobs. Core publication requires core artifact verification and the portable
   installed-wheel tests; v3 publication requires v3 artifact/vector verification
   and its clean-install smoke test. Each job downloads only its distribution's
   artifacts, checks them against that distribution's manifest, and publishes
   through the `pypi` environment using Trusted Publishing. A tag with
   `Publish-Python-v3: false` selects the portable distribution alone.

Manual workflow dispatch on the candidate tag verifies the selected distributions and runs the
post-build unit tests. Set `build-v3=false` to rehearse the portable release alone.
Only a tagged push publishes. Benchmark, soak, audit, documentation, and crate
work are outside this Python publishing workflow.

## Trusted Publisher

Configure a PyPI Trusted Publisher for each of `calc-flow-python` and
`calc-flow-python-v3` with this repository, the `release.yml` workflow filename,
and the `pypi` GitHub environment. Each publication job requests short-lived
OIDC credentials with `id-token: write`. No long-lived PyPI token or
`skip-existing` option is used.

## Release procedure

1. [Freeze the release at request time](release-snapshot.md). Never include
   later merges. Keep the reviewed candidate checked out for every package.
2. Reuse the successful PR checks. The release workflow runs artifact
   verification and six installed-wheel tests before uploading. For an
   optional portable rehearsal, run
   `gh workflow run release.yml --ref "$candidate_tag" -f build-v3=false`.
   Use `build-v3=true` to include the v3 checks.
3. Confirm `HEAD` still matches the recorded candidate with
   `python scripts/verify_release_snapshot.py` after `git fetch --no-tags origin main`.
   Derive the tag from the frozen request version.

   ```bash
   release_tag="calc-flow-python-v${release_version:?set the planned release version}"
   ```

   Create the annotated tag for both distributions:

   ```bash
   git tag -a "$release_tag" -m "Release calc-flow-python $release_version"
   ```

   For a portable-only release, use this tag command with a second message
   paragraph:

   ```bash
   git tag -a "$release_tag" -m "Release calc-flow-python $release_version" \
     -m "Publish-Python-v3: false"
   ```

   Push the tag after creating it:

   ```bash
   git push origin "$release_tag"
   ```

4. Approve the `pypi` deployments when prompted. Confirm PyPI lists ten
   portable wheels and one source distribution. If the release includes the
   v3 distribution, confirm it lists eighteen wheels.

The publication jobs are independent; a failure in one does not roll back files
already uploaded for the other. PyPI versions and files are immutable. If either
upload is incomplete, resolve the problem and use a new calendar version for the
next attempt.
