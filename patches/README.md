# patches/ — STAGED diffs, NOT applied (gate law)

These files are parked here as evidence + ready-to-apply diffs. Recipe law: archive-first BEFORE
any registry edit is allowed, and the LANE-REGISTRY dsv41 line / pack-identity seed wait for the
HF publish (the registry line gets the HF URLs; the pack-identity seed gets the published tree's
config sha).

- `registry-dsv41-recipe.diff` — the dsv41 LANE-REGISTRY.yaml launch/measured line for the 1214
  UNCENSORED canon. Apply at publish/crowning time, together with the boot-manifest seed.
- `pack-identity-seed.diff` — spark1:/home/jaita/lane-logs/pack-identity.json seed. Apply AFTER
  HF publish (DO NOT APPLY yet — gate law). sparkDash renders the new label automatically from
  the boot manifest via this seed; no sparkDash code change required.
