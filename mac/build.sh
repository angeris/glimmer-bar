#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then
    uv sync --locked --inexact
else
    uv sync --locked --managed-python --python 3.12
fi
python=.venv/bin/python
base=$("$python" -c 'import sys; print(sys.base_prefix)')
lib=$("$python" -c 'import sys; print("lib/python%d.%d" % sys.version_info[:2])')
name=$(plutil -extract CFBundleExecutable raw mac/Info.plist)
version=$(plutil -extract CFBundleShortVersionString raw mac/Info.plist)
out=${BUILD_DIR:-build}
app=$out/$name.app
archive=$out/$name-$version.zip
res=$app/Contents/Resources
engine=$res/engine
icons=.run/mac/Glimmer.iconset
mkdir -p "$icons" "$app/Contents/MacOS" "$engine/bin" "$engine/$lib"
cp mac/Info.plist "$app/Contents/"
cp LICENSE "$res/"
swiftc -O -parse-as-library mac/Glimmer.swift mac/Energy.swift mac/Steering.swift -o "$app/Contents/MacOS/$name"
swiftc -parse-as-library mac/Artwork.swift -o .run/mac/icon
.run/mac/icon "$icons"
iconutil -c icns "$icons" -o "$res/Glimmer.icns"

# uv's managed macOS interpreter is relocatable. Keep the weights in the HF cache.
cp -L "$python" "$engine/bin/python3"
cp serve.py glimmer.py glp.py metal.py chat.py verify.metal mac/app_setup.py "$engine/"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude '/site-packages' \
    --exclude 'test' --exclude 'idlelib' --exclude 'tkinter' --exclude '_tkinter*' \
    "$base/$lib/" "$engine/$lib/"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude 'tests' \
    --exclude '/mlx/include' ".venv/$lib/site-packages/" "$engine/$lib/site-packages/"
# Resolve uv's Python installation path inside the bundle, even after it moves.
"$python" - "$engine/$lib"/_sysconfigdata_*.py <<'PY'
import sys
from pathlib import Path
for path in map(Path, sys.argv[1:]):
    data = path.read_text().replace(sys.base_prefix, "@PREFIX@")
    path.write_text(data + """
import sys
for key, value in build_time_vars.items():
    if isinstance(value, str):
        build_time_vars[key] = value.replace("@PREFIX@", sys.base_prefix)
""")
PY
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent --norsrc "$app" "$archive"
du -sh "$app" "$archive"
if [[ ${1:-} == --dmg ]]; then
    uvx dmgbuild==2.0.0 -s mac/dmg.py -D app="$app" "$name $version" "$out/$name-$version.dmg"
fi
