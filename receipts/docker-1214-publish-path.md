# Docker publish receipts — 1214 window (2026-12-17)

Owner order: "Push all your changes, let's do this!" (publish staging for the dsv41 1214 line).
Executed by the oracle publish subagent this evening; everything below is tool-verified output.

## 1. Auth state (both nodes)

- **spark1 (192.168.2.185)**: `~/.docker/config.json` auths = `ghcr.io` (credential present, user
  `styles01`) and `nvcr.io`. Push ran from here. (Credential value NOT reproduced anywhere.)
- **spark2 (10.200.0.2, via spark1 as jaita)**: no `~/.docker/config.json` at all — not needed;
  both nodes hold identical image IDs and the push was done from spark1 only.

## 2. Images verified on BOTH nodes before any action

| Image | ID (both nodes) |
|---|---|
| `dsv41-serve:v6` | `263d86097817` |
| `dsv41-serve:v6-ablitp` | `ae7043dd29e7` (= v6 base + one forward-ported plain-BF16 loader file) |
| `dsv41-serve:v52rc-c1214` | `685b3a732515` (dev lineage — NOT pushed) |
| `dsv41-serve:v52rc` | `e22c11908a3d` (already public on ghcr from earlier work; archived anyway) |

## 3. Archive-first gate (recipe law: before ANY registry action)

Dev-lineage images archived tar+md5 BEFORE the push:

- spark1: `/home/jaita/trash/image-publish-20261217/` (`docker save`, log `archive.log`,
  ARCHIVE-START 12:36:10 → ARCHIVE-DONE 12:41:39 EST), `md5sums-20261217.txt`:
  - `dsv41-serve-v52rc-c1214-20261217.tar` — 25,124,189,184 B, md5 `9f8d9d875c9b5965bc66cbc396a0dcc1`
  - `dsv41-serve-v52rc-20261217.tar` — 25,124,029,952 B, md5 `528da24d44f063779a3be0137d9eb932`
- Mac: `/Volumes/1TBSSDClawd/platform/image-archives/20261217/` — both tars copied off-node and
  md5-verified on the Mac side, byte-identical (same md5 values as above).
- fadvise DONTNEED sweep applied to the touched tree after I/O: 4 files / 50.2 GB evicted;
  buff/cache 8→5 GB; lane stayed healthy (memguard + heatcap armed, lane untouched).

## 4. Push executed (ghcr.io — the namespace the repo already links)

- `docker push ghcr.io/styles01/dsv41-serve:v6` → digest `sha256:700a2afeb86c...` (13:11:42 EST)
- `docker push ghcr.io/styles01/dsv41-serve:v6-ablitp` → digest `sha256:085962a0c58f...` (13:11:48 EST)
- Push log: spark1 `/tmp/ghcr-push-1214.log` (PUSH-START 13:11:16 EST, both done in ~32 s).
- Independent verification from the Mac (anonymous manifest fetch, HTTP 200):
  - `ghcr.io/styles01/dsv41-serve:v6` config digest `sha256:263d860978174...` = image ID `263d86097817`
  - `ghcr.io/styles01/dsv41-serve:v6-ablitp` config digest `sha256:ae7043dd29e71...` = image ID `ae7043dd29e7`
- v52rc-c1214 stays unpublished (dev lineage, per recipe law it is private-or-archive only).

## 5. Exact push commands (for the owner's registry of choice — reference)

Already done for ghcr (above). If a different registry/namespace is ever wanted:

```bash
# on spark1 (from the verified local images; replace REGISTRY/REPO as owner decides)
docker tag dsv41-serve:v6        <REGISTRY>/<REPO>/dsv41-serve:v6
docker tag dsv41-serve:v6-ablitp <REGISTRY>/<REPO>/dsv41-serve:v6-ablitp
docker push <REGISTRY>/<REPO>/dsv41-serve:v6
docker push <REGISTRY>/<REPO>/dsv41-serve:v6-ablitp

# no-creds fallback (tarball staging already proven this evening):
docker save dsv41-serve:v6 -o dsv41-serve-v6-20261217.tar         # stage in trash/image-publish-20261217/
docker save dsv41-serve:v6-ablitp -o dsv41-serve-v6-ablitp-20261217.tar
md5sum *.tar > md5sums.txt && rsync -a *.tar *.txt DEST:/wherever/   # then docker load at the target
```

## 6. Standing notes

- Recipe `container:` stays `dsv41-serve:v6-ablitp` (internal names unchanged). Arena submission
  needs a PUBLIC image ref — by then `ghcr.io/styles01/dsv41-serve:v6-ablitp` is public and can be
  referenced, or a `dsf-serve:` alias repo per the canonical-alias doc if the owner prefers.
- Do NOT push `dsv41-serve:v52rc-c1214` anywhere (dev lineage; archived this evening).
