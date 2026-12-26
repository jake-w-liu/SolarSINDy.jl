#!/usr/bin/env bash
# Download the plotting library, so that the dashboard also works without a connection to the internet.
# Without this file the page loads the same version from the public server of the library.
set -euo pipefail
cd "$(dirname "$0")"
VERSION=4.4.0      # also named in public/app.js
SHA256=4b29097454a18212a93c807946f475714bbc18c54cada8ae062589156330013f
FILE=public/vendor/plotly.min.js
mkdir -p public/vendor
echo "Downloading Plotly ${VERSION} to ${FILE} …"
curl -fsSL "https://cdn.plot.ly/plotly-${VERSION}.min.js" -o "$FILE.part"
if command -v sha256sum >/dev/null; then found=$(sha256sum "$FILE.part"); else found=$(shasum -a 256 "$FILE.part"); fi
if [ "${found%% *}" != "$SHA256" ]; then
  rm -f "$FILE.part"
  echo "error: the downloaded file is not the known release of Plotly ${VERSION}, so it was deleted." >&2
  exit 1
fi
mv -f "$FILE.part" "$FILE"
echo "Done ($(du -h "$FILE" | cut -f1)). The dashboard now uses the local copy."
