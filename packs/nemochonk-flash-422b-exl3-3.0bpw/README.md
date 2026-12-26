# NemoChonk-Flash-422B EXL3 3.0bpw — vision-enabled quant pack (canonical)

**This pack has working vision baked in.** Download the weights from
`aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw` on HF, load as an EXL3 quant of
Mistral-5-Flash-422B, serve. No post-processing, no grafting, one click.

Quickstart: runbook `runbooks/mistral-flash-422b-vision.md` (build → serve → verify).

The graft tool below exists for one narrow case: owners of the ORIGINAL
Mia-AiLab 3.0bpw base pack (which shipped text-only with a corrupt MTP file)
who want to repair that copy in place instead of re-downloading.


**Status: CANONICAL 2026-12-25** — lane `mistral-flash` serves text+image on
HyperFlare (TP2 across 2× DGX Spark GB10), core `gb10-tp2-202612250709`.

## One-time finding

Mia-AiLab's `NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` pack ships
**text-only**: no vision tensors, no `vision_encoder` block in `params.json`,
and a **corrupted `model-mtp.safetensors` copy** (the public copy is clean —
compare sha256 `dce873752f689a5af6b3bc41c4d66daa0c5c4cd4c0703a3bdc71633a35223816`
before serving MTP).

The unquantized release
`mistralai/NemoChonk-Flash-422B-A24B-Preview` @ `5941d164b2d55751022d52304750b9878eafac29`
carries the full Pixtral-family vision tower: **276 BF16 tensors
(3,394,281,472 B payload)**, all inside `consolidated-00013-of-00013.safetensors`
plus the `vision_encoder` block in its `params.json`.

## Graft

Single script, idempotent, ranged downloads only (no full-file pulls):

```bash
python3 packs/nemochonk-flash-422b-exl3-3.0bpw/graft_vision.py \
  --pack /path/to/nemochonk-flash-422b-exl3-3.0bpw
```

It writes `vision-tower.safetensors` into the pack, merges `params.json →
vision_encoder` (image_token_id 10, break 12, end 13; 30 layers; hidden 2048;
patch 14; spatial_merge 2; max_image_size 1540), and extends
`model.safetensors.index.json` (+276 entries, `metadata.total_size` recomputed).

Originals land in `<pack>/.vision-graft-backup/`. After grafting, rebuild the
serving core and re-run image probes.

## Serving law (HyperFlare m5-flash, DGX Spark GB10 UMA)

- Tower must load **BF16** (`quantize_nvfp4=False` in the EXL3 prepare path).
  In-memory NVFP4 tower + NVFP4 activation kernels collapses features:
  every image reads as "solid black square" while flat colors leak through.
- Engine-side image prep / patch packing / merger permutation verified correct
  (merge-block order, CHW patch flatten, F.unfold channel-major merger — with
  unit tests in the engine repo). If images look wrong after a graft, check the
  extraction offsets FIRST: safetensors `data_offsets` are relative to the
  data-block start (8 + header_len), not the file start. Our first graft was
  331,440 B early — exactly the header length — and every per-tensor parity
  check "passed" because both sides read the same shifted bytes.
- GB10 UMA compact vision caps one image at 1,024 patches ≈ 448×448 px
  (larger images are refused by the server contract).
- Verified live 2026-12-25: 6/6 image probes correct
  (red square/stripes/halves/cat portrait all named correctly), text quality
  unchanged (France→Paris), drafting unchanged.

## MTP note

Draft (MTP) serving needs the canonical `model-mtp.safetensors`
(sha256 `dce87375…23816`, 6,521,895,112 B — a lossless passthrough of the
release MTP layer). Local copies were corrupted in our estate; the public
publisher file is clean. Verify before serving at `--mtp-draft-tokens ≥ 1`.

## Publishable artifacts

- This repo: `graft_vision.py` + this doc (method; no weights rehosted).
- `aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw-vision` on HF: the grafted
  `vision-tower.safetensors`, the two patched metadata files, and this README —
  patch-pack only; the base quant pack stays with its publisher.

## A note on parameter counts

HF's automatic parameter counter reads EXL3 packed tensor shapes and shows a
much smaller number (~90B). The model is **422B total / 24B active** per the
base model card ([mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview));
the displayed count is an artifact of EXL3 packing.

## License

The base quant pack and the vision tower derive from weights governed by
Mistral's research license (MRL): use of the grafted pack is governed by the
terms you (or your organization) accepted for the underlying model weights.
The graft tooling in this repository is our own code.
