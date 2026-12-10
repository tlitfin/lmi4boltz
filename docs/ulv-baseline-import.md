# Importing the working 6 GB baseline

Status: **source not yet imported**. The changes in the [roadmap](ulv-development.md) are an inventory, not 21 recovered commits. Keep original upstream history and don't start a second optimization pass until the reconstructed baseline is reviewed.

## Evidence and decisions

| Change group | Evidence from development | Import decision |
| --- | --- | --- |
| Early input, template and recycling memory changes (B01–B05) | Development reached the template Pairformer; the exact earlier diffs have not been independently recovered. | Recover from the successful tree and backups. Don't infer patch contents from an OOM traceback. |
| Triangle multiplication, attention and transition (B06–B08) | Sequential failures moved through these operators; the transition installer reported a CUDA FP32 comparison on one small fixture. | Recover and validate each logical change independently where possible. One fixture is not end-to-end equivalence. |
| Template aggregation (B09) | The first installer rejected its expected source text; a revised installer was issued. | Use the actual installed source delta, not the failed installer or a presumed revision. |
| Bulk trunk, diffusion and confidence changes (B10–B20) | A later combined patch progressed into the trunk; one local full run subsequently completed on an RTX 3050 6 GB. | Split the bulk changes only where source dependencies make the split intelligible. Label grouped changes honestly when intermediate snapshots are missing. |
| Checkpoint and resume (B21) | Local installer checks were reported. A completed full run does not demonstrate recovery after interruption. | Separate commit and test. Mark interrupted CUDA resume as unverified until demonstrated. |

The full run establishes feasibility on one input, not a timed speedup or a general memory guarantee. The hosted comparison used different MSA and sampling settings; it is a structural sanity check, not an equivalence gate. Keep all private inputs and outputs out of this public fork.

## Capture the source privately

Run this **from the checkout that produced the successful run**, after any editing stops. Nothing here changes the working tree or pushes to GitHub. The archive intentionally includes existing ignored or untracked source backups under `src` and `tests`, unlike a Git diff. Review the file list and contents before sharing; do not post this bundle on a pull request.

```bash
(
  set -eu
  cd "$(git rev-parse --show-toplevel)"
  umask 077
  out=$(mktemp -d "$HOME/lmi4boltz-baseline.XXXXXX")
  git rev-parse HEAD > "$out/base.txt"
  git status --short --untracked-files=all -- src tests pyproject.toml > "$out/status.txt"
  git diff --binary HEAD -- src tests pyproject.toml > "$out/working-tree.patch"
  tar --exclude=__pycache__ --exclude='*.pyc' -czf "$out/source.tar.gz" src tests pyproject.toml
  (cd "$out" && sha256sum base.txt status.txt working-tree.patch source.tar.gz > SHA256SUMS)
  tar -czf "$out.tar.gz" -C "$out" base.txt status.txt working-tree.patch source.tar.gz SHA256SUMS
  printf '%s\n' "$out.tar.gz"
)
```

If any relevant code lives outside those paths, or any of the paths contains private inputs, add or exclude those files explicitly before transferring the bundle. Keep the unredacted capture local.

## From capture to a reviewable baseline

1. Verify the bundle hashes and base commit. Compare the patch, source snapshot and ignored backups. Keep the capture immutable and work in a separate checkout.
2. Start a baseline branch from the verified base. For each commit record the problem, source evidence, decision, test result and unverified behavior. Report exactly which tests ran; don't date reconstructed commits as historical events. Don't import backups or installers as production source by accident.
3. Compare the accumulated source diff against the captured working tree, including newly added source files. Record every intentional difference. Run small regression tests before the existing inference entry point. Use approved local inputs for the GPU check; publish only permitted results and synthetic test fixtures.
4. Open a baseline draft PR. Retain the logical commits when merging rather than squashing them into one. Issues are optional; use them for independently actionable work, not as a substitute for commits. Keep profiling and any new optimization in later PRs.

Commit body template: `Problem:`, `Decision:`, `Source evidence:`, `Verification:`, `Unverified:`. A fresh benchmark should record the software and hardware configuration and compare identical inputs, weights and run settings.
