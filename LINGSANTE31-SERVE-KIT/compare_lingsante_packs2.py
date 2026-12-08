import json

oc = json.load(open('/tmp/off_config.json'))
uc = json.load(open('/tmp/our_config.json'))
oi = json.load(open('/tmp/off_index.json'))
ui = json.load(open('/tmp/our_index.json'))

print("=== quantization_config official ===")
print(json.dumps(oc.get('quantization_config'), indent=1))
print("=== quantization_config ours ===")
print(json.dumps(uc.get('quantization_config'), indent=1))

print("=== swiglu/clamp keys ===")
for k in sorted(set(oc) | set(uc)):
    if 'swiglu' in k.lower() or 'limit' in k.lower() or 'clamp' in k.lower():
        print(" ", k, "| official:", json.dumps(oc.get(k))[:160], "| ours:", json.dumps(uc.get(k))[:160])
toc = oc.get('text_config', {})
tuc = uc.get('text_config', {})
for k in sorted(set(toc) | set(tuc)):
    if 'swiglu' in k.lower() or 'limit' in k.lower():
        print("  text.", k, "| official:", json.dumps(toc.get(k))[:160], "| ours:", json.dumps(tuc.get(k))[:160])

print("=== layer0/1 gate scale names in ours index ===")
wo, wu = oi.get('weight_map', {}), ui.get('weight_map', {})
hits_o = [k for k in wo if 'layers.0.mlp.gate' in k or 'layers.1.mlp.gate' in k]
hits_u = [k for k in wu if 'layers.0.mlp.gate' in k or 'layers.1.mlp.gate' in k]
print("official:", hits_o)
print("ours:", hits_u)

print("=== shared tensor shard-name check (same shards?) ===")
# do shared tensors at least map to the same shard INDEX position (first 6 chars of filename)?
same_pos = same_name = 0
for k in list(wo)[:0]:
    pass
sample = [k for k in wo if k in wu][:2000]
for k in sample:
    if wo[k] == wu[k]:
        same_name += 1
print(f"shared sample=2000 mapped to same shard filename: {same_name}")

print("=== linear_proj vision tensors ===")
lo = sorted(k for k in wo if 'linear_proj' in k)
lu = sorted(k for k in wu if 'linear_proj' in k)
print("official:", lo[:10])
print("ours:", lu[:10])
