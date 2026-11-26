/* Wrapper around tesseract.js's worker.
 * Tesseract downloads its English model as ".../eng.traineddata.gz", but the artifact host
 * doesn't serve .gz files, so the same bytes are published as vendor/eng-traineddata.wasm.
 * This redirects that one request; everything else goes through unchanged.
 */
"use strict";
const realFetch = self.fetch.bind(self);
self.fetch = (url, opts) =>
  String(url).endsWith("/eng.traineddata.gz")
    ? realFetch(new URL("vendor/eng-traineddata.wasm", self.location.href).href, opts)
    : realFetch(url, opts);
importScripts("vendor/tesseract-worker.min.js");
