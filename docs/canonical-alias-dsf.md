# Canonical internal alias — `dsf` (owner direction 2026-12-17, internal use; staged)

Owner: "let's create a canonical name for our own internal use (getting rid of the -v4 suffix etc.)"

Proposal (staged; nothing renamed yet):
- **Short alias / internal canonical name: `dsf`** — reads as DeepSeek-Flash; drops the "v4"/"v41"
  generation marker (generation changes will be handled by pack tags, e.g. `dsf@1214`,
  `dsf@1017` in receipts/docs if disambiguation is needed).
- **Display alias: `DeepSeek-Flash`** — human-facing form of the same.
- Wire/served set on the NEXT ablit boot: `dsf DeepSeek-Flash dsv41 DeepSeek-4.1-Flash vision`.
  - `DeepSeek-4.1-Flash` MUST remain served: Loca's larryspark profile points at that exact wire
    name; removing it breaks her config (alias law).
  - `dsv41` kept for one transition cycle so existing scripts/receipts keep resolving, then retired.
- Container/tag family for future builds: `dsf-serve:<tag>` (current images keep their proven names;
  no rename of running/committed images — scripts + receipts reference them).
- Registry lane key: keep `dsv41` as the machine key; new docs/recipes use `dsf`.
- HF naming is separate and already fixed by the owner: "…-UNCENSORED", rest of the naming
  convention unchanged → `DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED` (org pending confirm).
