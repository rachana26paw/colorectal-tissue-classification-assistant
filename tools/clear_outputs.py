import json, pathlib
changed = 0
for p in pathlib.Path(".").rglob("*.ipynb"):
    if ".venv" in p.parts or ".ipynb_checkpoints" in p.parts:
        continue
    nb = json.loads(p.read_text(encoding="utf-8"))
    dirty = False
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code" and (c.get("outputs") or c.get("execution_count") is not None):
            c["outputs"] = []
            c["execution_count"] = None
            dirty = True
    if nb.get("metadata", {}).pop("widgets", None) is not None:
        dirty = True
    if dirty:
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        changed += 1
        print("cleared", p)
print("files changed:", changed)
