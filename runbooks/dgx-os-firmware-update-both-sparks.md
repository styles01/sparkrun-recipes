# DGX OS + FIRMWARE UPDATE — BOTH SPARKS (STAGED 2026-12-22, PENDING OWNER WINDOW)

**Status: STAGED. Fires ONLY when James names the window. No step of this file runs early.**

One dark window, one reboot each box: OS packages (kernel 7.0.0-1028, driver 580.196.07,
DGX 7.6.0 metas) + all 3 pending firmware capsules (EC 3.13.7 / SoC 2.158.15 / USB-PD 0.5.25).
Both boxes in the SAME pass — TP2 pair wants matched kernel/driver across ranks.

## Pre-captured state (2026-12-22, evidence)

| | spark1 (larryspark) | spark2 (10.200.0.2) | Target after window |
|---|---|---|---|
| DGX OS (OTA) | 7.5.0 (Jul 2026) | 7.6.0 (Oct 2026) | 7.6.0 / current pkg set |
| Kernel | 7.0.0-1027-nvidia | 7.0.0-1019-nvidia | 7.0.0-1028-nvidia |
| GPU driver | 580.196.07 | 580.178.04 | 580.196.07 (noble-security) |
| EC firmware | 0x03000508 (3.5.8) | same | 0x03000d07 = 3.13.7 |
| SoC FW | pending 0x02009e0f | same | 0x02009e0f (2.158.15 class) |
| USB-C PD FW | pending 0x00000519 | same | 0x00000519 (0.5.25) |

NVIDIA current (checked 12-22): DGX OS 7.6.0 / driver 580.178.04 / kernel 7.0.0-1019 / EC 3.13.7
/ SoC 2.158.15 / USB-PD 0.5.25 — repo packages are ahead of the notes table; the fwupd trio is
exactly the October-2026 release firmware. ConnectX-7, NVMe, UEFI dbx/KEK/UEFI-CA = all current.

---

## HARD SAFETY RULES FOR THIS WINDOW (read before step 1)

- **FIRMWARE FLASH = NO POWER CUT.** All three capsules install during the NEXT reboot
  (before the OS loads). Cutting power mid-flash can brick the box irreversibly.
  From `fwupdmgr update` until each box is back and verified: **no HA plug cycles, no plug
  automation, no pull-the-plug.** James freezes/discharges any HA automation touching
  switch.attic_larryspark_dgx_spark / _spark2 for the window duration.
- **No resident lane anywhere when we start.** Mechanical gate first (below), then teardown.
- **The -1024 kernel lesson (owners' forum, Oct '26):** a reboot-loop bug existed on -1024;
  NVIDIA shipped a workaround package in Nov. We target -1028 which is past it. If ANY box
  reboots more than twice without sshd coming up: STOP touching it, capture what you can,
  report — never cut power during the loop, grub fallback happens after it settles.
- **RAM-visibility watch:** owners reported ~7.2 GiB less visible RAM on the 7.0 kernel
  series. After first boot, MemAvailable is gates-checked (step 6) before any relight.

## Sudo mechanics

Password-sudo (no NOPASSWD). Verified feed pattern — the script reads the password line
from stdin once, `sudo -S -v`, then rides `sudo -n` for the rest; feed per hop in the
Mac→spark1→spark2 chain (estate-hygiene §10/10a/10b). Write each box script to /tmp first
(scp), never inline. If the agent terminal refuses the sudo-stdin shape, the four
sudo-touching command lines below go to JAMES's own terminal verbatim — his call at window
time. PW never appears in any command string, script, receipt, or chat line.

---

## STEP 0 — Preflight (~30 min)

```bash
# Mechanical residency gate — ONE command, both nodes (skill spark-lanes):
for H in larryspark 10.200.0.2; do
  U=$(ssh -o BatchMode=yes $H "free -g | awk 'NR==2{print \$3}'")
  P=$(ssh -o BatchMode=yes $H "pgrep -c -f 'vllm serve|sd-cli|python.*serve' || echo 0")
  echo "$H used=${U}G procs=$P -> $([ "${U:-0}" -ge 100 ] || [ "${P:-0}" -gt 0 ] && echo RESIDENT || echo CLEAR)"
done
```

0.1 James said GO + window named. Announce the dark window in chat (lane consumers watch it).
0.2 Drain-gate read on the resident lane (NEVER while running/waiting > 0):
    `curl -s http://192.168.2.185:8000/metrics | grep -E 'num_requests_running|num_requests_waiting'`
0.3 `docker ps` BOTH nodes — any container I did not start (fresh StartedAt, unfamiliar
    name) = James may be on the box: stand down, report, wait for his word.
0.4 Capture pre-state to `spark1:~/lane-logs/dgx-update-<YYYYMMDD>/` (mkdir both boxes):
    versions table above, `fwupdmgr get-updates` full output, `df -h /` + `/var` (need
    ≥5 GB free for packages on each), `free -g`, `nvidia-smi`, `uptime`, dmesg tail.
0.5 TP2 canon pre-fire: verify `/tmp/dsv41-serve.sh` EXISTS and matches the registry dsv41
    launch line ENV VERBATIM on BOTH nodes (TP2 CANON LAW — script-file fires only, no
    inline env).
0.6 Confirm HA plug automations frozen (James's confirm word; record it in the receipt dir).

## STEP 1 — Teardown dsv41 (both ranks)

```bash
# canonical stop (registry dsv41.stop) — via the recipe launcher, env per registry launch line:
ssh larryspark 'cd /home/jaita/dsv41_recipe && HEAD=10.200.0.1 WORKER=10.200.0.2 \
  MODEL_DIR=/home/jaita/models/dsv41-1214-avifenesh-2.79bpw TEXT_ONLY=0 \
  IMAGE=dsv41-serve:v6-ablitp bash scripts/launch/dsv41_tp2.sh down'
```
Verify teardown by EFFECT, not exit code: container gone (`docker ps -a`), :8000 dark
(`ss -ltn`), MemAvailable actually rose, `nvidia-smi --query-compute-apps`
EMPTY on both (ghost-rule awareness — any pinned residue here is checked, not assumed).

## STEP 2 — OS packages (both nodes, ~20–40 min)

```bash
# per node (spark2 relays via spark1-hop; script scp'd to /tmp, fed via stdin per §10):
sudo apt-get update
apt-get -s dist-upgrade | grep '^Inst '   # human review of the set BEFORE install
sudo DEBIAN_FRONTEND=noninteractive apt-get -y -o Dpkg::Options::="--force-confdef" \
  -o Dpkg::Options::="--force-confold" full-upgrade
```
Expected set: linux-image-nvidia-hwe-24.04 / linux-nvidia-hwe-24.04 → 7.0.0-1028,
nvidia-driver-580-open → 580.196.07, dgx-release → 7.6.0 (spark1), dgx-spark-ota-update-meta,
dgx-dashboard/dgx-oobe*, nvidia-dgx-telemetry, cuda-toolkit-config-common metas.
**Any package NOT in that class = STOP and look before installing it.**
apt may ask to restart services / handle dpkg prompts — confdef/confold + noninteractive
keeps it headless; reboot comes later in one pass anyway.

## STEP 3 — Stage the 3 firmware capsules (both nodes)

```bash
fwupdmgr refresh --force          # latest LVFS metadata
fwupdmgr get-upgrades             # confirm exactly: EC 0x03000d07 + SoC 0x02009e0f + USB-PD 0x00000519
fwupdmgr update -y                # downloads + STAGES capsules (installs at next reboot)
fwupdmgr get-updates              # confirm staged / pending-reboot state
```
If fwupd refuses without root on either step, that command joins the owner-terminal batch
(fwupd typically needs polkit-root on some ops). Staging is proven when get-updates no
longer offers the download and the three devices show a reboot-pending state.

## STEP 4 — Reboot both, firmware flashes (~15 min/box, flash is silent)

```bash
sudo systemctl reboot             # spark2 first, then spark1, ~5 min apart
```
- **NO plug touching until verified back.** Flash happens off-OS before boot; give each
  box up to **15 min** before declaring anything wrong. No output exists to watch — patience
  is the tool.
- Boot-watch: ping until up, ssh banner, `uptime` **seconds-old** (proves the cycle took),
  `nvidia-smi` clean cuInit + no compute apps, `docker ps` normal.
- A box that boot-loops (>2 boots, no sshd) — see hard rules: stop, report, no power cut.

## STEP 5 — Post-boot firmware verification (both nodes)

```bash
fwupdmgr get-updates              # expect: nothing pending; "latest available" set only
fwupdmgr get-devices --show-all-devices | grep -A3 -iE 'Embedded Controller|SoC|USB-C PD'
                                  # EC version 0x03000d07 (=3.13.7), SoC 0x02009e0f, USB-PD 0x00000519
fwupdmgr get-history              # all three Success
uname -r                          # 7.0.0-1028-nvidia (both)
nvidia-smi | head -4              # Driver 580.196.07 (both)
cat /etc/dgx-release              # spark1: dgx-release 7.6.0
```
**RAM gate (blocks relight if failed):** `free -g` — MemAvailable must read the proven GB10
headroom (~110+ GiB free of 121.69 with lane down). If it reads ~7 GiB lower than this
window's pre-state, STOP, report to James — that is the RAM-visibility regression, and the
dsv41 KV math cannot be trusted on that number.
Run `oom-preflight.sh` per node and record its verdict line in the receipt dir.

## STEP 6 — Estate re-arm (after BOTH nodes verified)

1. **L9 HEAT CAP (mandatory, volatile on reboot):**
   `PW=$(grep -m1 '^SUDO_PASSWORD=' ~/.hermes/.env | cut -d= -f2 | tr -d '"')`
   `ssh larryspark "PW=\"$PW\" /home/jaita/heatcap.sh"` → expect `All done.` x2,
   clocks ≤2200, cpu ceiling 2808000, `HEATCAP-DONE`.
2. **sse-shim re-arm (spark1, per dsv41 stream-contract note):** re-insert the two DNAT
   rules (position 1, tag sse-shim-loca-contract) + `sudo systemctl start spark-shim-8020`;
   verify :8020 answers over the loopback and the shim unit is active.
3. **keepalive-8000 re-arm:** `~/sparkrun-recipes/scripts/keepalive-8000.sh` on spark1.
4. **deciserv sidecar :8710 up** (laya-gguf provider, CPU-only — lane contract).

## STEP 7 — Relight dsv41 (canonical, verbatim)

Fire the registry `dsv41.launch` line EXACTLY as written — env verbatim, script-file
fire (no inline JSON through ssh) via `dsv41_tp2.sh up`:
MODEL_DIR=/home/jaita/models/dsv41-1214-avifenesh-2.79bpw · KV_BYTES=1400000000 (1.5e9
BANNED, 1.4e9 proven-fit) · UTIL=0.85 · MAX_SEQS=3 · SPEC dspark k=6 with
draft_parallel_config tp=2 · IMAGE=dsv41-serve:v6-ablitp · SERVED='dsf DeepSeek-Flash
dsv41 DeepSeek-4.1-Flash vision'. Boot 5–6 min to ready; ready time goes in the receipt.

## STEP 8 — L8 verification before "done"

- TRUTH-CHECK passes: `/v1/models` == SERVED set, @262144 (Mac door, through the shim).
- TP2 liveness = all three: :25000 ring shows world-size peers (not a loopback pair);
  spark2 rank RAM resident (~107–115 GiB class); real completion returns text.
- Live gen: `15+27` → 42, plus a Paris/prose probe.
- Boot manifest written (`current-boot-manifest.json` + history) — writer fires in the
  launcher post-truth-check; confirm file mtimes.
- `sparkdash-role-proof.sh` (manual-fire rule) + sparkDash :5555 relit if it went dark.
- fadvise sweeper both boxes (window rule for heavy work on touched nodes).

## STEP 9 — Bookkeeping

- Registry `dsv41.last_verified` gets a one-line update: window fired, versions gained,
  all L8 checks green, receipts path.
- Ledger `workspace/ledger/LANE-STATUS.md` updated same session.
- Receipt dir contents (pre/post state, fwupd outputs, boot timings, MemAvailable) stay
  in `~/lane-logs/dgx-update-<date>/` on spark1 (logs layer only — no shards).
- Report to James: before/after versions, firmware confirm, relight timing, one-line
  RAM-gate reading.

---

## ROLLBACK / FAILURE MAP

| Failure | Response |
|---|---|
| New kernel misbehaves (perf/OOM/ram gate fails) | Old kernel -1027 (spark1) / -1019 (spark2) remains in grub → boot-select it from console (or `grub-reboot`), pin it, report; driver downgrade `apt install nvidia-driver-580-open=580.178.04-...` available from the repo cache. |
| Reboot loop after flash (the -1024 signature) | NO power cut. Let it settle (>2 loops → capture logs via any console/serial option), then grub-fallback to the pre-window kernel, hold new kernel, report to James. |
| Flash aborted mid-capsule (get-history shows Failed) | Do NOT retry blind and do NOT power-cycle; capture, report — fwupd capsules can usually be re-run on the next boot, but the decision goes to James. |
| Box unreachable post-flash and every door dark | Only then is HA plug-cycle the recovery (owner-authorized default) — and ONLY after the ≥15-min flash window has safely passed. |
| RAM-visibility regression present | Window halts before relight; kernel fallback or accepted-with-new-KV-math is JAMES's call with the numbers. |

**Firmware is one-way:** fwupd has no downgrade capsule for EC/SoC/USB-PD. That is the one
leg with no undo — which is exactly why the no-power-cut rule is absolute.
