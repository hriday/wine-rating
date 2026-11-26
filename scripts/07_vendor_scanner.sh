#!/bin/sh
# Fetch the label-scanner libraries into site/vendor/ (gitignored, ~12 MB).
# They are published next to the page instead of loaded from a CDN, because the artifact
# sandbox only lets a page fetch its own files (the OCR engine downloads its language model
# and WebAssembly core at run time).
#
#   tesseract.js 6.0.1       text recognition (OCR), runs in the browser
#   tesseract.js-core 6.0.0  its WebAssembly engine (LSTM-only builds, with and without SIMD)
#   @tesseract.js-data/eng   English model ("best_int": accurate and small)
#   libheif-js 1.19.8        HEIC/HEIF decoder for browsers that can't open iPhone photos
#
# Run from the project root:   sh scripts/07_vendor_scanner.sh
set -eu
OUT=site/vendor
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
( cd "$TMP" && npm pack --silent tesseract.js@6.0.1 tesseract.js-core@6.0.0 @tesseract.js-data/eng@1.0.0 libheif-js@1.19.8 >/dev/null )
for f in "$TMP"/*.tgz; do d="$TMP/$(basename "$f" .tgz)"; mkdir -p "$d"; tar xzf "$f" -C "$d"; done
cp "$TMP"/tesseract.js-6.0.1/package/dist/tesseract.min.js "$OUT/"
cp "$TMP"/tesseract.js-6.0.1/package/dist/worker.min.js "$OUT/tesseract-worker.min.js"
cp "$TMP"/tesseract.js-core-6.0.0/package/tesseract-core-simd-lstm.wasm.js "$OUT/"
cp "$TMP"/tesseract.js-core-6.0.0/package/tesseract-core-lstm.wasm.js "$OUT/"
# Renamed: the artifact host doesn't serve .gz files; the page fetches it and hands tesseract the bytes.
cp "$TMP"/tesseract.js-data-eng-1.0.0/package/4.0.0_best_int/eng.traineddata.gz "$OUT/eng-traineddata.wasm"
cp "$TMP"/libheif-js-1.19.8/package/libheif-wasm/libheif-bundle.js "$OUT/"
ls -la "$OUT"
