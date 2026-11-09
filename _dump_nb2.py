import json
from pathlib import Path

nb = Path("notebooks/exploration.ipynb")
data = json.loads(nb.read_text(encoding="utf-8"))
for i, c in enumerate(data.get("cells", [])):
    if i < 36:
        continue
    src = "".join(c.get("source", []))
    if not src.strip():
        continue
    print(f"\n--- cell {i} ({c.get('cell_type')}) ---")
    print(src[:4000])
    if len(src) > 4000:
        print("...[truncated]...")
