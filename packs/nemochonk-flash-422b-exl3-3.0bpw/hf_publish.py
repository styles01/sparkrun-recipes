import json
import os
import shutil

from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
REPO = "aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw-vision"
P = "/home/jaita/downloads/vision-pack-hf"

README = """---
license: other
license_name: mistral-research-license
tags:
- mistral
- vision
- exl3
- dgx-spark
---

# NemoChonk-Flash-422B-A24B - EXL3 3.0bpw + OFFICIAL VISION TOWER (patch pack)

**Patch pack** - not a full model. Graft these files onto
Mia-AiLab's `NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` to gain OFFICIAL
vision (Pixtral-family tower). Full method + serving law:
github.com/styles01/sparkrun-recipes -> `packs/nemochonk-flash-422b-exl3-3.0bpw/`

## Files

- `vision-tower.safetensors` - the 276 BF16 tower tensors (3,394,281,472 B payload),
  byte-exact range extraction from `mistralai/NemoChonk-Flash-422B-A24B-Preview`
  @ `5941d164b2d55751022d52304750b9878eafac29`, shard 13.
- `model.safetensors.index.json` - the grafted weight_map (+276 entries) with
  recomputed `metadata.total_size` = 175,431,667,914.
- `params.json` - with the release `vision_encoder` block merged
  (image_token_id 10 / break 12 / end 13, 30 layers, hidden 2048, patch 14,
  spatial_merge 2, max_image_size 1540).
- `graft_vision.py` - the idempotent script that performs the same graft
  (ranged HTTP fetches, no full-file download).

## Serve law (HyperFlare m5-flash, DGX Spark GB10)

Tower loads BF16 (`quantize_nvfp4=False`). GB10 compact vision caps one image
at 1,024 patches (about 448x448 px). Verified: cat portrait, red square,
stripes, and half-screen color probes all correct on TP2 over 2x DGX Spark.

## MTP

MTP serving requires the canonical `model-mtp.safetensors`
(sha256 `dce873752f689a5af6b3bc41c4d66daa0c5c4cd4c0703a3bdc71633a35223816`,
6,521,895,112 B - a lossless passthrough of the release MTP layer).
Verify your copy before serving at `--mtp-draft-tokens >= 1`.
"""

os.makedirs(P, exist_ok=True)
with open(P + "/README.md", "w") as f:
    f.write(README)
shutil.copy(
    "/home/jaita/sparkrun-recipes/packs/nemochonk-flash-422b-exl3-3.0bpw/graft_vision.py",
    P + "/graft_vision.py")

# integrity reference
h = os.popen("sha256sum " + P + "/vision-tower.safetensors").read().strip()
print("tower sha256:", h[:120])

api.upload_file(
    path_or_fileobj=P + "/vision-tower.safetensors",
    path_in_repo="vision-tower.safetensors",
    repo_id=REPO, repo_type="model")
print("tower-uploaded")
for f in ["model.safetensors.index.json", "params.json", "graft_vision.py", "README.md"]:
    api.upload_file(path_or_fileobj=P + "/" + f, path_in_repo=f,
                    repo_id=REPO, repo_type="model")
print("ALL-UPLOADED")
info = api.repo_info(REPO, files_metadata=True)
print("repo files:", [(s.rfilename, s.size) for s in info.siblings])
