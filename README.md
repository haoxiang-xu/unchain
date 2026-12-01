# Local clone recovery archive — 2026-11-30

These branches preserve old local work before disk cleanup. They are **UNVALIDATED archival snapshots**, not approved changes or release evidence. No main/dev branch, release tag or PR was changed by this archive.

Keep the original PuPu and Unchain working directories. Large duplicate clones, generated dependencies, indexes and old packaging copies are being removed after remote verification. Private acceptance databases are retained only in a protected local directory at the owner’s request; no database or credentials are uploaded here.

## Saved branches

- [codex/archive/20261130/unchain-484-original-e557bcf4](https://github.com/haoxiang-xu/unchain/tree/codex/archive/20261130/unchain-484-original-e557bcf4) — `e557bcf46af3960582da03a7bc0d11c2f860b318`
- [codex/archive/20261130/unchain-dev-worktree-3dc22b33](https://github.com/haoxiang-xu/unchain/tree/codex/archive/20261130/unchain-dev-worktree-3dc22b33) — `3dc22b337eff1c90517816577937fc4102caa21e`
- [codex/archive/20261130/unchain-node-layout-da651d36](https://github.com/haoxiang-xu/unchain/tree/codex/archive/20261130/unchain-node-layout-da651d36) — `da651d362f23fbed1af4d91d26203ac48bedf704`
- [codex/archive/20261130/unchain-stash-6bf53c01](https://github.com/haoxiang-xu/unchain/tree/codex/archive/20261130/unchain-stash-6bf53c01) — `6bf53c01bd9c18110b9a48cb3144bf9e6642df29`
- [codex/archive/20261130/unchain356-stash-236c3afb](https://github.com/haoxiang-xu/unchain/tree/codex/archive/20261130/unchain356-stash-236c3afb) — `236c3afbde0fff2a05af938430f208f331026f94`

To recover, fetch the required branch into a new local checkout. For a branch whose name includes `stash`, fetch its commit and use `git stash apply <SHA>`; original stash parents retain the index and optional untracked-file tree. Worktree snapshots retain their original base as a commit parent. Review and test any recovered work before using it.

Safe source-only recovery artifacts from older backups will be linked here after their extraction, privacy checks and upload complete. No raw captured chats, settings, traces or logs belong in this public archive.
