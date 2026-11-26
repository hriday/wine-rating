# Third-party notices

The MIT License covers this project's own code. `scripts/07_vendor_scanner.sh` downloads the
following libraries into `site/vendor/` (gitignored, not part of this repository); they keep
their own licences when you deploy them:

| Package | Version | Licence | Used for |
|---|---|---|---|
| [tesseract.js](https://github.com/naptha/tesseract.js) | 6.0.1 | Apache-2.0 | On-device label text recognition |
| [tesseract.js-core](https://github.com/naptha/tesseract.js-core) | 6.0.0 | Apache-2.0 | Tesseract OCR engine compiled to WebAssembly |
| [@tesseract.js-data/eng](https://github.com/naptha/tessdata) | 1.0.0 | Apache-2.0 | English recognition model |
| [libheif-js](https://github.com/catdad-experiments/libheif-js) | 1.19.8 | LGPL-3.0 | Decoding iPhone HEIC photos in the browser (libheif + libde265) |

Data: weather from Open-Meteo (CC BY 4.0, attribution required); fire detections from NASA FIRMS.
Critic scores are not included; see `data/ratings_sources.md`.
