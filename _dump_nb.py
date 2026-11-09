import json
from pathlib import Path

for nb in Path("notebooks").glob("*.ipynb"):
    data = json.loads(nb.read_text(encoding="utf-8"))
    print("=" * 60, nb.name)
    for i, c in enumerate(data.get("cells", [])):
        src = "".join(c.get("source", []))
        if not src.strip():
            continue
        print(f"\n--- cell {i} ({c.get('cell_type')}) ---")
        print(src[:3500])
        if len(src) > 3500:
            print("...[truncated]...")
