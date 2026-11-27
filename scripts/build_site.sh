#!/usr/bin/env bash
# Assemble the static GitHub Pages site in _site/:
#   web/*                 the browser interface (HTML, CSS, JS, Web Worker, Python bridge)
#   glacier_thermal/*.py  the unchanged simulation package, loaded into Pyodide by worker.js
# Used by .github/workflows/deploy.yml and for local testing:
#   bash scripts/build_site.sh && python3 -m http.server 8000 --directory _site
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf _site
mkdir -p _site/glacier_thermal
cp -R web/. _site/
cp glacier_thermal/*.py _site/glacier_thermal/

# List the package files so the Web Worker knows what to load.
python3 - <<'PY'
import json, pathlib
files = sorted(p.name for p in pathlib.Path("glacier_thermal").glob("*.py"))
pathlib.Path("_site/glacier_thermal/manifest.json").write_text(json.dumps({"files": files}, indent=2))
print("glacier_thermal files:", ", ".join(files))
PY
touch _site/.nojekyll
echo "Site built in _site/"
