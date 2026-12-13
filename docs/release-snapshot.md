# Freeze the release at request time

**Every release uses the code on `main` when the user requested it. No
change merged later may enter that release.** The request date sets the
calendar version even if verification crosses midnight. Python and Rust share
one snapshot for all builds, retries, and uploads.

## Record the request

Record the full `main` SHA immediately when the request arrives, before
preparation or checks. Use the recorded SHA if resuming an existing request.
If the exact revision is uncertain, establish it from the repository history
and request time before proceeding. Never substitute today's branch tip.

In a fresh checkout, set `release_version` to the request date in `YYYY.M.D`
form and `request_sha` to that full revision. Create the annotated request
tag once. Neither of the two snapshot tags starts a publication.

```bash
request_tag="release-request-v${release_version:?set the request version}"
git tag -a "$request_tag" "${request_sha:?set the recorded main SHA}" -m "Freeze release request $release_version"
git push origin "refs/tags/$request_tag"
git switch -c "codex/release-$release_version" "$request_sha"
```

## Prepare and pin the candidate

Prepare only the aligned versions, lockfiles, release notes, examples, and
necessary release tooling. Submit a PR against `main`. Never merge or rebase
newer work into the branch or cherry-pick later changes. If a conflict
prevents approval, stop and report it. Keep the original scope unless the
user starts a new release request.

After specialist review and successful required CI, record the reviewed
**PR head SHA** as `candidate_sha`. Merge with a merge commit so the reviewed
SHA stays reachable. The integration commit may contain newer work and
must never be used for packaging. Pin the reviewed SHA once.

```bash
candidate_tag="release-candidate-v${release_version:?set the request version}"
git switch --detach "${candidate_sha:?set the reviewed PR head SHA}"
git fetch --no-tags origin main
git tag -a "$candidate_tag" "$candidate_sha" -m "Freeze reviewed candidate $release_version"
python scripts/verify_release_snapshot.py && git push origin "refs/tags/$candidate_tag"
```

Both workflows check the annotated request and candidate tags, ancestry,
absence of intervening merges, and the permitted release changes. They
reject runtime edits and dependency changes. The candidate must already
be in the history of `main`. Later merges do not invalidate it. Never move
or overwrite either tag. If validation fails, stop before publication.

## Publish the same revision

Keep the checkout detached at the validated candidate. Follow the
[Python](python-release.md#release-procedure) and
[Rust](rust-release.md#publish-after-review) instructions for the selected
packages. Reuse the PR results. The tagged workflows verify the actual
artifacts before uploading. A manual rehearsal is optional and targets
`release-candidate-v<version>` via **Run workflow** or `gh workflow run --ref`.
Use the same candidate on retries. A failure or a moving `main` never
authorizes a different build input.
