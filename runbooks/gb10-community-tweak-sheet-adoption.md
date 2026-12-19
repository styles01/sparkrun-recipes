# GB10 Community Tweak Sheet — adoption decision (Oracle, 2026-12-09)

Source: @0xWhiteMage cheat-sheet thread https://x.com/0xWhiteMage/status/2130578445302178285
(pics: pbs.twimg.com/media/HZFRrwXaIAAg26w.jpg + HZFRrwOaAAA5Guo.jpg; author's
paste-ready command reply 2130578446409503213). Cross-check: the sheet's lived
exactly matches estate history (611MHz stuck clocks, -lgc 0,2200 = our own L9 heat
cap 10/27). Credibility: HIGH. All spark actions GATED on James opening a window
(Gordon HOLD t_9f52ee8f active). NOTHING in this file was executed.

Live status checked 2026-12-09 (spark1): read_ahead_kb = **128 (default)**,
earlyoom NOT installed, chrony NOT installed, system default target =
**graphical.target** (GNOME up — headless default was silently lost!), heatcap.sh
v6 present (manual re-apply; no boot unit), launcher drop_caches FAILING
("drop_caches needs sudo -n → password required", seen in today's relaunch log).

## Verdict per sheet item

| # | Sheet item | Verdict | Notes |
|---|-----------|---------|-------|
| I | chrony + `# rtcsync` fix stuck clocks; 611MHz stuck = unplug AC 5min | OPTIONAL | Not observed on estate; harmless add. The 611MHz recovery procedure is worth noting for triage. |
| II | `-lgc 0,2200` + P-core 2808–3000MHz cap | **ALREADY LAW (L9)** | We run this (heatcap.sh v6, 10/27). Improve: make it a **systemd oneshot boot unit** (our own unit, NOT al-engr.com's third-party one) instead of manual post-boot re-apply. |
| III | multi-user.target, 0.5GB display reservation, disable bt/cups/snapd/dgx-dashboard, drop caches + compact pre-load | **ADOPT** | spark1 is back on graphical.target (regression). Disable NVIDIA's dgx-dashboard (our dash is sparkDash container). Fix the launcher drop_caches sudo -n failure using the documented password-sudo flow. |
| IV | `read_ahead_kb = 8192` on NVMe → ~half model-load time (kernel 6.17), resets on reboot | **ADOPT — biggest win** | We are at 128 default. Directly cuts our 100–400GB pack loads AND swap-proxy P1 swap times. Persist via udev rule or the boot unit. |
| V | earlyoom `-m 5,3 -s 100,100`; NEVER apt purge desktop (pulls 1,078 pkgs) | **ADOPT** | Estate has OOM history (SSH OOM protection is standing practice). earlyoom is the missing complement. |
| VI | October 2026 NVIDIA firmware fixes fans stopping on headless idle | **CHECK** | Verify firmware date at window; fans-airflow-only matches our thermal doctrine. |

## Execution plan (one window, both boxes, ~15 min)
1. **read_ahead (IV):** `lsblk` the nvme dev → `echo 8192 | sudo tee /sys/block/nvme0n1/queue/read_ahead_kb` + persist: udev rule `/etc/udev/rules.d/60-gb10-readahead.rules` (`ACTION=="add|change", KERNEL=="nvme0n1", ATTR{queue/read_ahead_kb}="8192"`) — verify value after reboot.
2. **earlyoom (V):** `sudo apt-get install -y earlyoom`; set `EARLYOOM_ARGS="-m 5,3 -s 100,100"` in /etc/default/earlyoom; `systemctl enable --now earlyoom`.
3. **headless default (III):** `sudo systemctl set-default multi-user.target` + shrink/verify display reservation; disable NVIDIA dgx-dashboard service; leave sparkDash alone. (GNOME stays one script away, unchanged doctrine.)
4. **drop_caches fix (III):** in lane launch scripts, replace bare `drop_caches` attempt with the password-sudo pattern already in heatcap.sh (`PW` from Mac env, piped through ssh) — kills today's "sudo: a password is required" failure.
5. **heatcap boot unit (II):** write `/etc/systemd/system/gb10-heatcap.service` (oneshot, ExecStart=/home/jaita/heatcap.sh) + validate via heatcap.sh after a reboot.
6. **firmware check (VI):** query installed NVIDIA fw package date; update only if Oct-2026 fw or newer missing.
7. **(optional) chrony (I):** install + comment rtcsync.
All steps append a boot-rule note: re-verify heatcap + read_ahead post-reboot.

## Verification
- Before/after: `read_ahead_kb` value, `free -g` large-free-block delta pre-load,
  model-load wall time for one pack (registry-canon launch), earlyoom active state,
  post-reboot persistence of both the clock cap and read_ahead.
