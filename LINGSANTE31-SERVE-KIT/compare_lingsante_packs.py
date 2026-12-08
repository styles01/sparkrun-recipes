import json

def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        print("ERR", p, e)
        return None

off, our = load('/tmp/off_api.json'), load('/tmp/our_api.json')
oc, uc = load('/tmp/off_config.json'), load('/tmp/our_config.json')
oi, ui = load('/tmp/off_index.json'), load('/tmp/our_index.json')

if off and our:
    o = {s['rfilename']: s.get('size') for s in off.get('siblings', [])}
    u = {s['rfilename']: s.get('size') for s in our.get('siblings', [])}
    print(f"API: official files={len(o)} ours files={len(u)}")
    print("only-official:", sorted(set(o) - set(u))[:8])
    print("only-ours:", sorted(set(u) - set(o))[:8])
    shard = lambda d: {k: v for k, v in d.items() if k.endswith('safetensors') and isinstance(v, int)}
    so, su = shard(o), shard(u)
    mm = {k: (so[k], su[k]) for k in set(so) & set(su) if so[k] != su[k]}
    print(f"shard byte-size mismatches: {len(mm)} of {len(set(so) & set(su))} shared shards")
    for k, v in sorted(mm.items())[:6]:
        print("  ", k, v)
    if not mm and set(so) == set(su):
        print("SHARDS: official == ours at byte-size level")
    # total pack bytes
    print("official total safetensors bytes:", sum(so.values()))
    print("ours total safetensors bytes:", sum(su.values()))

if oc and uc:
    same = json.dumps(oc, sort_keys=True) == json.dumps(uc, sort_keys=True)
    print("config.json identical:", same)
    if not same:
        for k in sorted(set(oc) | set(uc)):
            if oc.get(k) != uc.get(k):
                ov = json.dumps(oc.get(k))[:220]
                uv = json.dumps(uc.get(k))[:220]
                print("  cfg-diff key:", k, "\n    official:", ov, "\n    ours:", uv)

if oi and ui:
    wo, wu = oi.get('weight_map', {}), ui.get('weight_map', {})
    inter = set(wo) & set(wu)
    print(f"index: official tensors={len(wo)}  ours={len(wu)}  shared={len(inter)}")
    print("total_size official:", oi.get('total_size'), " ours:", ui.get('total_size'))
    diff = [k for k in inter if wo[k] != wu[k]]
    print("tensor->shard mapping mismatches among shared:", len(diff), diff[:5])
    only_o = sorted(set(wo) - set(wu))
    only_u = sorted(set(wu) - set(wo))
    print(f"tensors only in official: {len(only_o)}", only_o[:12])
    print(f"tensors only in ours: {len(only_u)}", only_u[:12])
