/* Label scanner: decode ONE photo and hand back a small copy for text recognition.
 *
 * Runs in a Web Worker (its own thread) so that a hostile or broken file can't freeze the
 * page: the page gives this worker a time limit and calls worker.terminate() if it runs
 * over, which frees all of its memory at once. The page has already checked the file's
 * declared size before sending it here (see inspectImage in scan.js).
 *
 * Nothing is stored: the photo arrives as an in-memory Blob, the full-size pixels are
 * dropped as soon as the small copy exists, and the worker itself is thrown away afterwards.
 */
"use strict";

self.onmessage = async (e) => {
  const { file, kind, maxSide } = e.data;
  try {
    let out;
    try {
      // 1. The browser's own decoder: JPEG, PNG, WebP everywhere; HEIC in Safari.
      //    createImageBitmap also applies the camera's rotation (EXIF orientation).
      const bmp = await createImageBitmap(file);
      out = shrinkBitmap(bmp, maxSide);
      bmp.close();
    } catch (err) {
      if (kind !== "heif") throw err;
      // 2. HEIC in Chrome/Firefox: decode with libheif (WebAssembly), loaded only when needed.
      out = await decodeHeif(await file.arrayBuffer(), maxSide);
    }
    self.postMessage({ ok: true, width: out.width, height: out.height, data: out.data }, [out.data.buffer]);
  } catch (err) {
    self.postMessage({ ok: false, error: String((err && err.message) || err) });
  }
};

function fit(w, h, maxSide) {
  const s = Math.min(1, maxSide / Math.max(w, h));
  return [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))];
}

function shrinkBitmap(bmp, maxSide) {
  const [w, h] = fit(bmp.width, bmp.height, maxSide);
  const cv = new OffscreenCanvas(w, h), ctx = cv.getContext("2d");
  ctx.drawImage(bmp, 0, 0, w, h);
  return { width: w, height: h, data: ctx.getImageData(0, 0, w, h).data };
}

let LIB = null;
async function decodeHeif(buffer, maxSide) {
  if (!LIB) { importScripts("vendor/libheif-bundle.js"); LIB = self.libheif(); }
  const images = new LIB.HeifDecoder().decode(new Uint8Array(buffer));
  if (!images || !images.length) throw new Error("No picture found inside this HEIC file.");
  const img = images[0], W = img.get_width(), H = img.get_height();
  // Second check, now from the decoder's own reading of the file.
  if (W * H > 50e6 || W > 16384 || H > 16384) throw new Error("This photo is too large to read safely.");
  const full = new Uint8ClampedArray(W * H * 4);
  // display() reports through a callback; wrapping it in a Promise works whether it fires now or later.
  const ready = await new Promise((res) => img.display({ data: full, width: W, height: H }, res));
  if (!ready) throw new Error("Couldn't decode this HEIC file.");
  images.forEach((im) => im.free && im.free());
  return boxShrink(ready.data, W, H, maxSide);
}

/* Average blocks of pixels down to the target size. Done by hand because a full-size
   canvas can exceed phone limits (iOS caps canvases at about 16 megapixels). */
function boxShrink(src, W, H, maxSide) {
  const [w, h] = fit(W, H, maxSide), out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor((y * H) / h), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * H) / h));
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor((x * W) / w), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * W) / w));
      let r = 0, g = 0, b = 0, n = 0;
      for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
        const i = (yy * W + xx) * 4; r += src[i]; g += src[i + 1]; b += src[i + 2]; n++;
      }
      const o = (y * w + x) * 4; out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; out[o + 3] = 255;
    }
  }
  return { width: w, height: h, data: out };
}
