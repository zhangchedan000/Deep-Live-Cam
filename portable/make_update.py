"""Pack the code-only update of a built app folder.

    python portable/make_update.py <app folder> <out folder> [notes]

Writes DeepLiveCam-update.zip and update.json (see modules/app_update.py).
"""

import hashlib
import json
import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.app_update import MANIFEST_NAME, PACKAGE_NAME, UPDATABLE  # noqa: E402

app, out = sys.argv[1], sys.argv[2]
notes = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(out, exist_ok=True)
build = open(os.path.join(app, "modules", "_build.py"), encoding="utf-8").read()
version = re.search(r'VERSION = "([^"]+)"', build).group(1)
runtime = re.search(r'RUNTIME = "([^"]+)"', build).group(1)

package = os.path.join(out, PACKAGE_NAME)
count = 0
with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as zf:
    for base, dirs, files in os.walk(app):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            full = os.path.join(base, name)
            rel = os.path.relpath(full, app).replace(os.sep, "/")
            if any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in UPDATABLE):
                zf.write(full, rel)
                count += 1
data = open(package, "rb").read()
manifest = {"version": version, "runtime": runtime, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "notes": notes[:2000]}
with open(os.path.join(out, MANIFEST_NAME), "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2)
print(f"{PACKAGE_NAME}: {count} files, {len(data) / 1e6:.1f} MB, version {version}, runtime {runtime}")
