#!/bin/bash
# Kill crash-loop fires + verify pack identity vs the public HF repo
ssh -o BatchMode=yes -o ConnectTimeout=12 jaita@192.168.2.185 \
  "pkill -f 'arena-submit-guarded.py deepseek' 2>/dev/null; echo killed; \
   docker ps --format '{{.Names}}' | head -3; \
   grep -m2 -E 'Manifest|sha256|deepseek_v41_exl3' /home/jaita/models/dsv41-1214-avifenesh-2.79bpw/MANIFEST.sha256 2>/dev/null | head -2"
echo "=== HF repo check ==="
python3 - <<'PYEOF'
import json, urllib.request
try:
    d = json.load(urllib.request.urlopen("https://huggingface.co/aitamedia/DeepSeek-V4.1-Flash-1214-EXL3-2.79bpw-UNCENSORED", timeout=20))
    print("HF-REPO-OK sha:", d.get("sha","")[:16], "| gated:", d.get("gated"), "| files:", len(d.get("siblings",[])))
except Exception as e:
    print("HF-ERR:", str(e)[:100])
PYEOF
