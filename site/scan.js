/* Label scanner: photo -> text -> (region, vintage).
 *
 * Everything runs on the viewer's device. The photo is never uploaded or saved:
 *   1. inspectImage  reads only the file's header bytes to learn its real type and declared
 *                    pixel size, and rejects anything too big BEFORE decoding. This is the
 *                    defence against "decompression bombs" (a small file that claims to be
 *                    enormous, e.g. a HEIC with thousands of tiles).
 *   2. decodeSmall   decodes in a throwaway Web Worker with a time limit, and returns a
 *                    copy at most 1,800 px on its longest side.
 *   3. recognise     runs text recognition (tesseract.js) on that small copy, in another
 *                    throwaway worker.
 *   4. matchLabel    finds the region and vintage in the text (pure function, no network).
 * Afterwards the page keeps only the recognised text and the match, in memory.
 */
"use strict";

const LIMITS = {
  bytes: 30 * 1024 * 1024, // 30 MB: covers 48 MP iPhone HEICs; RAW/ProRAW files are bigger
  pixels: 50e6,            // 50 megapixels declared size
  side: 16384,             // longest side, pixels
  items: 400,              // items inside a HEIC (tiles, thumbnails, metadata); a 48 MP iPhone photo has ~200
  header: 1024 * 1024,     // bytes read for the header check
  decodeMs: 25000,
  ocrMs: 90000,
};
const OCR_SIDE = 1800;

class ScanError extends Error {}

/* ---------- 1. header check: real type and declared size, without decoding ---------- */
async function inspectImage(file) {
  if (!file || !file.size) throw new ScanError("That file is empty.");
  if (file.size > LIMITS.bytes)
    throw new ScanError(`This photo is ${(file.size / 1048576).toFixed(0)} MB; the limit is 30 MB. Take a regular photo (not RAW or ProRAW) or a screenshot of it.`);
  const b = new Uint8Array(await file.slice(0, LIMITS.header).arrayBuffer());
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const ascii = (i, n) => String.fromCharCode(...b.subarray(i, i + n));
  let kind, dims;
  // Trust the bytes, not the file name or the browser's guess at its type.
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) { kind = "jpeg"; dims = jpegSize(b, dv); }
  else if (b.length > 24 && b[0] === 0x89 && ascii(1, 3) === "PNG") { kind = "png"; dims = ascii(12, 4) === "IHDR" ? [dv.getUint32(16), dv.getUint32(20)] : null; }
  else if (b.length > 30 && ascii(0, 4) === "RIFF" && ascii(8, 4) === "WEBP") { kind = "webp"; dims = webpSize(b, dv, ascii); }
  else if (b.length > 12 && ascii(4, 4) === "ftyp") { kind = "heif"; dims = heifSize(b, dv, ascii); }
  else throw new ScanError("This doesn't look like a photo. Use a JPEG, PNG, WebP or HEIC (iPhone) image.");
  if (!dims || !(dims[0] > 0 && dims[1] > 0)) throw new ScanError("Couldn't read this photo's size, so it wasn't opened. Try taking the photo again or saving it as a JPEG.");
  const [w, h] = dims, px = dims[2] || w * h; // HEIC reports the largest area declared anywhere
  if (w > LIMITS.side || h > LIMITS.side || px > LIMITS.pixels)
    throw new ScanError(`This image says it is ${w.toLocaleString()} × ${h.toLocaleString()} pixels, which is too large to open safely. Use a normal camera photo.`);
  return { kind, width: w, height: h };
}

function jpegSize(b, dv) {
  let i = 2;
  while (i + 9 < b.length) {
    if (b[i] !== 0xff) return null;
    const m = b[i + 1];
    if (m === 0xff) { i++; continue; }                         // fill byte
    if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { i += 2; continue; }
    if (m === 0xda || m === 0xd9) return null;                // image data reached with no size
    // SOF0-15 except DHT (C4), JPG (C8) and DAC (CC) carry height then width.
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return [dv.getUint16(i + 7), dv.getUint16(i + 5)];
    i += 2 + dv.getUint16(i + 2);
  }
  return null;
}

function webpSize(b, dv, ascii) {
  const c = ascii(12, 4);
  if (c === "VP8 ") return [dv.getUint16(26, true) & 0x3fff, dv.getUint16(28, true) & 0x3fff];
  if (c === "VP8L") { const v = dv.getUint32(21, true); return [(v & 0x3fff) + 1, ((v >>> 14) & 0x3fff) + 1]; }
  if (c === "VP8X") return [1 + (b[24] | (b[25] << 8) | (b[26] << 16)), 1 + (b[27] | (b[28] << 8) | (b[29] << 16))];
  return null;
}

/* HEIC/HEIF/AVIF are "boxes" (size + 4-letter type) nested inside each other.
   The picture's size lives in meta > iprp > ipco > ispe; the number of items (tiles,
   thumbnails, Exif) in meta > iinf. We take the LARGEST size declared anywhere, so a
   file can't hide a huge item behind a small primary image. */
function heifSize(b, dv, ascii) {
  const brand = ascii(8, 4);
  if (!/^(heic|heix|hevc|hevx|heim|heis|mif1|msf1|avif|avis)$/.test(brand)) return null;
  let maxW = 0, maxH = 0, maxPx = 0, items = 0, sawMeta = false, steps = 0;
  const walk = (start, end, depth) => {
    let i = start;
    while (i + 8 <= end) {
      if (++steps > 20000 || depth > 8) throw new ScanError("This HEIC file is structured oddly, so it wasn't opened.");
      let size = dv.getUint32(i), hdr = 8;
      const type = ascii(i + 4, 4);
      if (size === 1) { if (i + 16 > end) return; size = dv.getUint32(i + 8) * 2 ** 32 + dv.getUint32(i + 12); hdr = 16; }
      else if (size === 0) size = end - i;
      if (size < hdr) throw new ScanError("This HEIC file is damaged, so it wasn't opened.");
      const body = i + hdr, stop = Math.min(i + size, end);
      if (type === "meta") { sawMeta = true; walk(body + 4, stop, depth + 1); }  // full box: skip version/flags
      else if (type === "iprp" || type === "ipco") walk(body, stop, depth + 1);
      else if (type === "iinf" && body + 6 <= stop) items = dv.getUint8(body) === 0 ? dv.getUint16(body + 4) : dv.getUint32(body + 4);
      else if (type === "ispe" && body + 12 <= stop) {
        const w = dv.getUint32(body + 4), h = dv.getUint32(body + 8);
        maxW = Math.max(maxW, w); maxH = Math.max(maxH, h); maxPx = Math.max(maxPx, w * h);
      }
      i += size;
    }
  };
  walk(0, b.length, 0);
  if (!sawMeta || !maxPx) return null;
  if (items > LIMITS.items) throw new ScanError(`This HEIC file contains ${items.toLocaleString()} pieces, far more than a camera photo, so it wasn't opened.`);
  return [maxW, maxH, maxPx];
}

/* ---------- 2. decode in a throwaway worker, with a time limit ---------- */
function decodeSmall(file, kind) {
  return new Promise((resolve, reject) => {
    const w = new Worker("scan-worker.js");
    const done = (fn, v) => { clearTimeout(timer); w.terminate(); fn(v); };
    const timer = setTimeout(() => done(reject, new ScanError("Opening this photo took too long, so it was stopped. Try a smaller photo or a screenshot.")), LIMITS.decodeMs);
    w.onmessage = (e) => e.data.ok ? done(resolve, e.data)
      : done(reject, new ScanError(kind === "heif" ? "Couldn't open this HEIC photo. Try saving it as a JPEG (on iPhone: Settings › Camera › Formats › Most Compatible)." : "Couldn't open this photo. It may be damaged."));
    w.onerror = () => done(reject, new ScanError("Couldn't open this photo. Your browser ran out of memory or the file is damaged."));
    w.postMessage({ file, kind, maxSide: OCR_SIDE });
  });
}

/* ---------- 3. text recognition, in another throwaway worker ---------- */
let tessLoading = null;
function loadTesseract() {
  if (window.Tesseract) return Promise.resolve();
  return tessLoading ||= new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = "vendor/tesseract.min.js"; s.onload = res;
    s.onerror = () => { tessLoading = null; rej(new ScanError("Couldn't load the text reader. Check your connection and try again.")); };
    document.head.appendChild(s);
  });
}

async function recognise(img, onProgress) {
  await loadTesseract();
  const base = new URL("vendor/", location.href).href;
  let worker, timer;
  let failNow;
  const timeout = new Promise((_, rej) => { failNow = rej; timer = setTimeout(() => rej(new ScanError("Reading the label took too long. Try a closer, straighter photo.")), LIMITS.ocrMs); });
  const cv = document.createElement("canvas");
  try {
    cv.width = img.width; cv.height = img.height;
    cv.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(img.data), img.width, img.height), 0, 0);
    const run = (async () => {
      worker = await Tesseract.createWorker("eng", 1, {
        // ocr-worker.js wraps tesseract's worker so its model download finds our renamed file.
        workerPath: new URL("ocr-worker.js", location.href).href, corePath: base,
        langPath: base.replace(/\/$/, ""), gzip: true, // tesseract adds its own "/"
        workerBlobURL: false,
        // Tesseract reports some failures here without rejecting its promise; fail fast instead of waiting.
        errorHandler: () => failNow(new ScanError("The text reader couldn't start. Reload the page and try again.")),
        cacheMethod: "none", // don't keep the language model in browser storage either
        logger: (m) => onProgress && m.status === "recognizing text" && onProgress(m.progress),
      });
      let text = (await worker.recognize(cv)).data.text || "";
      const m = matchLabel(text);
      if (!m.vintage || !m.candidates.length) {
        // Second look: labels often have a few big, scattered words (a large "2021") that the
        // first pass skips. Half size + "sparse text" mode (find text anywhere, in any order).
        onProgress && onProgress(0);
        const half = document.createElement("canvas");
        half.width = Math.round(cv.width / 2); half.height = Math.round(cv.height / 2);
        half.getContext("2d").drawImage(cv, 0, 0, half.width, half.height);
        await worker.setParameters({ tessedit_pageseg_mode: "11" });
        text += "\n" + ((await worker.recognize(half)).data.text || "");
        half.width = half.height = 0;
      }
      if (!matchLabel(text).vintage) {
        // Third look, for light text on a dark label (gold on black): the reader is trained on
        // dark text on light paper, so flip to an inverted grey copy and try once more.
        onProgress && onProgress(0);
        const inv = document.createElement("canvas");
        inv.width = cv.width; inv.height = cv.height;
        const ctx = inv.getContext("2d");
        ctx.filter = "grayscale(1) invert(1) contrast(1.4)";
        ctx.drawImage(cv, 0, 0);
        await worker.setParameters({ tessedit_pageseg_mode: "11" });
        text += "\n" + ((await worker.recognize(inv)).data.text || "");
        inv.width = inv.height = 0;
      }
      return text;
    })();
    return await Promise.race([run, timeout]);
  } finally {
    clearTimeout(timer);
    if (worker) worker.terminate().catch(() => {});
    cv.width = cv.height = 0; // release the pixels
  }
}

/* ---------- 3b. Claude reads the label (much better on curved bottles) ----------
   Uses the artifact's "sample" capability: the page asks Claude, on the VIEWER's own Claude
   account, with a reduced JPEG copy of the photo. The first time, the viewer is asked to allow
   it. Where that isn't possible (declined, not in a Claude viewer, offline) we fall back to the
   on-device reader above. Nothing is saved by this page either way. */
let claudeReady = null;
function claudeReader() {
  return claudeReady ||= (async () => {
    if (window.claude && window.claude.use) {               // inside claude.ai: the viewer's own account
      const sample = await window.claude.use("sample").catch(() => null);
      const lim = sample && await sample.limits().catch(() => null);
      if (lim && lim.images) return { kind: "artifact", sample };
    }
    const st = await serverStatus();                        // on wine.moosha.org: our small backend
    return st && st.enabled ? { kind: "server" } : null;
  })();
}
/* The site's backend (server/label_api.py) holds the Anthropic key; the browser never sees it.
   It allows a couple of reads a minute per visitor, more for the signed-in owner. */
let STATUS = null;
async function serverStatus(refresh) {
  if (STATUS && !refresh) return STATUS;
  try {
    const r = await fetch("api/status", { credentials: "same-origin", cache: "no-store" });
    STATUS = r.ok ? await r.json() : null;
  } catch { STATUS = null; }
  return STATUS;
}
const toBase64 = (blob) => new Promise((res, rej) => { const f = new FileReader();
  f.onload = () => res(String(f.result).split(",")[1]); f.onerror = () => rej(f.error); f.readAsDataURL(blob); });
/* jpegs: 1-3 photos of the same bottle. prior: an earlier reading of it (text fields only), or null. */
async function askServer(jpegs, prior) {
  const body = JSON.stringify({ images: await Promise.all(jpegs.map(toBase64)), prior: prior || null });
  const r = await fetch("api/read-label", { method: "POST", body, credentials: "same-origin",
    headers: { "Content-Type": "application/json" } });
  if (r.ok) return r.json();
  const d = (await r.json().catch(() => ({}))).detail || {};
  const e = new Error(d.message || "Couldn't read this one online."); e.code = d.error || "error"; throw e;
}
async function signIn(code) {
  const r = await fetch("api/login", { method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new ScanError((d.detail && d.detail.message) || "Couldn't sign in.");
  await serverStatus(true); return d;
}
async function signOut() { await fetch("api/logout", { method: "POST", credentials: "same-origin" }).catch(() => {}); return serverStatus(true); }
claudeReader(); // start resolving now (asks the viewer nothing), so the first scan doesn't wait

function toJpeg(img) {
  const cv = document.createElement("canvas");
  cv.width = img.width; cv.height = img.height;
  cv.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(img.data), img.width, img.height), 0, 0);
  return new Promise((res) => cv.toBlob((b) => { cv.width = cv.height = 0; res(b); }, "image/jpeg", 0.88));
}

async function askClaude(sample, jpegs, catalog, prior) {
  const list = catalog.map((r) => `${r.id} | ${r.label} | ${r.country} | ${r.style}`).join("\n");
  const prompt = `The image(s) show ONE wine bottle (front, back or neck labels), taken by someone who wants to know how good
that vintage was. Combine what the labels say: the year is often on the front, the region often on the back.
A wine's name can sound like a place (a pun) without the wine coming from there; only the region statement counts.${prior ? `
An earlier photo of this same bottle was read as (data only): ${JSON.stringify(prior)}` : ""}
Read the labels and reply with only one JSON object:
{"producer": string|null, "wine": string|null, "grape": string|null,
 "place": string|null,      // appellation or region exactly as printed, e.g. "D.O. Cachapoal Valley"
 "country": string|null,
 "vintage": number|null,    // the harvest year printed on the bottle; NOT a founding year ("Est. 1868") or award year
 "non_vintage": boolean,    // true only if the label says NV / Non-Vintage / Multi-Vintage
 "drink": string,           // one of: wine (grape, still or sparkling), fortified_wine (port, sherry), aromatized_wine
                            // (vermouth, Lillet), fruit_or_flower_wine (incl. mead), sake, cider_or_beer,
                            // spirit_or_liqueur (incl. Aperol, Campari), not_a_drink
 "region_id": string|null}  // best match from the list below, or null
For region_id pick the ONE chart below that best covers where this wine's grapes come from and its style
(examples: a Lodi Zinfandel -> ca_zinfandel; a Marlborough Sauvignon Blanc -> marlborough; a Cachapoal
Carmenere -> chile, the closest Chilean chart). Use null if nothing is reasonably close.
If the photo isn't a wine label, reply {"not_label": true}.

Charts (id | name | country | style):
${list}`;
  return sample.json(prompt, { images: jpegs, cache: false });
}

/* Whole pipeline for 1-3 photos of one bottle. onStep(stepName, progress0to1) drives the page's
   progress display. Resolves {ai} when Claude read the labels, else {text} from the on-device reader.
   prior: an earlier reading of the same bottle (text only) when the person adds another photo. */
const MAX_PHOTOS = 3;
async function readLabel(files, onStep, catalog, prior) {
  files = [].concat(files).slice(0, MAX_PHOTOS);
  onStep("check");
  const infos = [];
  for (const f of files) infos.push(await inspectImage(f));
  onStep("open");
  let imgs = [];
  for (let i = 0; i < files.length; i++) imgs.push(await decodeSmall(files[i], infos[i].kind));
  const info = infos[0];
  try {
    const reader = catalog ? await claudeReader() : null;
    let why = null;
    if (reader) {
      onStep("read");
      try {
        const jpegs = await Promise.all(imgs.map(toJpeg));
        const ai = reader.kind === "artifact" ? await askClaude(reader.sample, jpegs, catalog, prior) : await askServer(jpegs, prior);
        if (ai && typeof ai === "object") return { ai, info };
      } catch (e) {
        if (e && e.code === "cancelled") throw e;
        // Declined, rate-limited, or a hiccup: read it on this device instead.
        why = e && (e.code === "rate_limited" || e.code === "daily_cap") ? e.message : null;
      }
    }
    onStep("read", 0);
    let text = "";
    for (let i = 0; i < imgs.length; i++)
      text += (text ? "\n" : "") + await recognise(imgs[i], (p) => onStep("read", (i + p) / imgs.length));
    return { text, info, fallback: !!reader, why };
  } finally { imgs.forEach((im) => (im.data = null)); imgs = null; }
}

/* ---------- 4. match the text to a region and a vintage ---------- */
// [phrases, region, weight]. Appellations and villages weigh more than broad names.
const PLACES = [
  [["pauillac", "margaux", "saint julien", "st julien", "saint estephe", "st estephe", "pessac leognan", "haut medoc", "medoc", "listrac", "moulis", "graves"], "bordeaux", 3],
  [["saint emilion", "st emilion", "pomerol", "lalande de pomerol", "fronsac", "castillon"], "bordeaux_right", 3],
  [["bordeaux", "bordeaux superieur"], "bordeaux", 1],
  [["sauternes", "barsac"], "sauternes", 5],
  [["gevrey chambertin", "chambertin", "vosne romanee", "nuits saint georges", "nuits st georges", "chambolle musigny", "morey saint denis", "clos de vougeot", "vougeot", "echezeaux", "richebourg", "cote de nuits", "marsannay", "fixin"], "burgundy", 3],
  [["pommard", "volnay", "beaune", "cote de beaune", "savigny les beaune", "aloxe corton", "corton", "santenay", "monthelie", "auxey duresses"], "burgundy_beaune", 3],
  [["meursault", "puligny montrachet", "chassagne montrachet", "montrachet", "corton charlemagne", "chablis", "pouilly fuisse", "saint veran", "macon"], "burgundy_white", 4],
  [["bourgogne", "burgundy"], "burgundy", 1],
  [["champagne", "blanc de blancs", "blanc de noirs"], "champagne", 4],
  [["chinon", "bourgueil", "saumur champigny"], "loire_cabfranc", 4],
  [["vouvray", "savennieres", "montlouis", "coteaux du layon", "quarts de chaume", "bonnezeaux"], "loire_chenin", 4],
  [["sancerre", "pouilly fume", "menetou salon", "quincy", "reuilly"], "loire_sauvignon", 4],
  [["loire", "val de loire", "touraine", "anjou", "saumur"], "loire_sauvignon", 1],
  [["cote rotie", "hermitage", "crozes hermitage", "cornas", "saint joseph", "condrieu"], "rhone_north", 4],
  [["chateauneuf du pape", "gigondas", "vacqueyras", "rasteau", "cairanne", "lirac", "cotes du rhone"], "rhone_south", 4],
  [["rhone"], "rhone_south", 1],
  [["alsace"], "alsace", 4],
  [["barolo", "barbaresco", "langhe", "roero", "piemonte", "piedmont"], "piedmont", 4],
  [["bolgheri", "maremma", "bolgheri superiore"], "bolgheri", 4],
  [["brunello di montalcino", "brunello", "montalcino"], "brunello", 4],
  [["chianti classico", "chianti", "gallo nero"], "chianti", 4],
  [["toscana"], "chianti", 1],
  [["rioja", "rioja alta", "rioja alavesa", "rioja oriental"], "rioja", 4],
  [["ribera del duero"], "ribera", 5],
  [["priorat", "priorato"], "priorat", 5],
  [["douro"], "douro", 4],
  [["mosel", "mosel saar ruwer", "saar", "ruwer", "bernkastel", "piesport", "wehlener", "graacher", "urziger"], "mosel", 4],
  [["wachau", "kamptal", "kremstal", "smaragd", "federspiel"], "wachau", 4],
  [["osterreich", "austria", "gruner veltliner"], "wachau", 2],
  [["napa valley", "napa", "oakville", "rutherford", "stags leap", "howell mountain", "st helena", "calistoga", "mount veeder", "spring mountain", "diamond mountain", "coombsville"], "napa", 3],
  [["carneros"], "ca_chardonnay", 3],
  [["sonoma", "sonoma county", "sonoma coast", "alexander valley", "knights valley"], "ca_merlot", 2],
  [["russian river", "russian river valley", "sta rita hills", "santa rita hills", "anderson valley"], "ca_pinot", 3],
  [["dry creek", "dry creek valley", "lodi"], "ca_zinfandel", 3],
  [["paso robles", "central coast", "santa barbara", "santa ynez"], "ca_rhone", 3],
  [["california"], "napa", 1],
  [["willamette valley", "willamette", "dundee hills", "eola amity", "ribbon ridge", "chehalem", "oregon"], "oregon", 4],
  [["columbia valley", "walla walla", "red mountain", "yakima", "horse heaven hills", "wahluke", "washington state"], "washington", 4],
  [["barossa", "barossa valley", "mclaren vale", "eden valley"], "barossa", 4],
  [["south australia"], "barossa", 1],
  [["heathcote", "yarra valley", "grampians", "mornington", "rutherglen", "bendigo", "victoria"], "victoria", 3],
  [["central otago", "otago", "bannockburn", "gibbston"], "nz_pinot", 4],
  [["stellenbosch", "swartland", "franschhoek", "paarl", "western cape", "south africa", "wine of origin"], "south_africa", 3],
  [["mendoza", "valle de uco", "uco valley", "lujan de cuyo", "tupungato"], "mendoza", 4],
  [["argentina"], "mendoza", 2],
  [["colchagua", "maipo", "valle central", "cachapoal", "aconcagua", "apalta", "rapel"], "chile", 4],
  [["chile"], "chile", 2],
  [["okanagan", "okanagan valley", "naramata", "osoyoos", "similkameen", "golden mile", "british columbia"], "okanagan", 4],
  [["oliver"], "okanagan", 1],
  [["niagara", "niagara peninsula", "beamsville", "niagara on the lake", "twenty mile bench", "ontario"], "niagara", 4],
  [["finger lakes", "seneca lake", "keuka", "cayuga"], "finger_lakes", 4],
  [["rheingau", "rudesheim", "johannisberg", "hattenheim"], "rheingau", 4],
  [["tokaj", "tokaji", "aszu", "puttonyos"], "tokaj", 5],
  [["valpolicella", "amarone", "ripasso", "recioto"], "valpolicella", 5],
  [["prosecco", "valdobbiadene", "conegliano"], "prosecco", 5],
  [["rias baixas", "albarino", "val do salnes"], "rias_baixas", 5],
  [["jerez", "xeres", "sherry", "manzanilla", "amontillado", "oloroso", "sanlucar"], "jerez", 4],
  [["santorini", "assyrtiko", "vinsanto"], "santorini", 5],
  [["kakheti", "saperavi", "mukuzani", "kindzmarauli", "tsinandali", "rkatsiteli"], "kakheti", 4],
  [["bekaa", "lebanon"], "bekaa", 4],
  [["ningxia", "helan mountain"], "ningxia", 5],
  [["hunter valley", "pokolbin"], "hunter", 4],
  [["margaret river"], "margaret_river", 5],
  [["coonawarra"], "coonawarra", 5],
  [["tasmania", "tamar valley"], "tasmania", 5],
  [["marlborough", "wairau", "awatere"], "marlborough", 5],
  [["uruguay", "canelones"], "uruguay", 4],
  [["australia"], "barossa", 1],
  [["new zealand"], "nz_pinot", 1],
  [["deutschland", "germany"], "mosel", 1],
  [["portugal"], "douro", 1],
];
const GRAPES = {
  chardonnay: ["chardonnay"], pinot: ["pinot noir"], zin: ["zinfandel", "primitivo"], merlot: ["merlot"],
  cab: ["cabernet sauvignon", "cabernet"], cabfranc: ["cabernet franc"], rhone: ["syrah", "grenache", "mourvedre", "petite sirah", "viognier"],
  sauv: ["sauvignon blanc", "fume blanc"], chenin: ["chenin blanc", "chenin"], white: ["blanc", "white"], red: ["rouge", "red wine"],
};
const CAL = ["napa", "ca_chardonnay", "ca_merlot", "ca_pinot", "ca_zinfandel", "ca_rhone"];
const BURG = ["burgundy", "burgundy_beaune", "burgundy_white"];
const LOIRE = ["loire_cabfranc", "loire_chenin", "loire_sauvignon"];

const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

function editDistance(a, b, max) {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i]; let best = i;
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      best = Math.min(best, cur[j]);
    }
    if (best > max) return max + 1;
    prev = cur;
  }
  return prev[b.length];
}

/* Does the phrase appear in the text? Exact first; then allow small OCR slips
   (1 wrong letter from 7 characters, 2 from 11; short words like "graves" vs "grapes" must match exactly), never for short words. */
function findPhrase(text, tokens, phrase) {
  if (` ${text} `.includes(` ${phrase} `)) return phrase;
  const allow = phrase.length >= 11 ? 2 : phrase.length >= 7 ? 1 : 0;
  if (!allow) return null;
  const n = phrase.split(" ").length;
  for (let i = 0; i + n <= tokens.length; i++) {
    const win = tokens.slice(i, i + n).join(" ");
    if (editDistance(win, phrase, allow) <= allow) return win;
    // OCR often drops the space or hyphen: "nuitssaintgeorges"
    if (n > 1 && editDistance(tokens[i], phrase.replace(/ /g, ""), allow) <= allow) return tokens[i];
  }
  return null;
}

function findVintage(raw) {
  const now = new Date().getFullYear();
  // Fix the usual OCR digit slips inside 4-character number-ish words: 2O16 -> 2016, 2Ol9 -> 2019.
  const fixed = raw.replace(/\b[0-9OoIlSBZ|]{4}\b/g, (w) => (w.replace(/\D/g, "").length >= 2 ? w.replace(/[Oo]/g, "0").replace(/[Il|]/g, "1").replace(/S/g, "5").replace(/B/g, "8").replace(/Z/g, "2") : w));
  const found = [];
  for (const m of fixed.matchAll(/(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)/g)) {
    const y = +m[1], before = fixed.slice(Math.max(0, m.index - 14), m.index).toLowerCase();
    if (y > now) continue;
    if (/(est|since|depuis|founded|fonde|seit|desde|dal|anno|clas+e en)\.?\s*$/.test(before)) continue; // "Est. 1868", "since 1952"
    found.push(y);
  }
  // Letter-spaced years ("M A T E R  2 0 2 0" on stylish labels) come out as separate bits like
  // "2 0 2 0", "20 20" or "zo 20". Only if no normal year was found: join 2-4 neighbouring
  // short bits that make exactly four characters, fix the digit slips, and accept a real year.
  if (!found.length) {
    const DIGITISH = /^[0-9OoDdIlSBZz|]{1,2}$/, toks = raw.split(/\s+/);
    for (let i = 0; i < toks.length; i++) for (let n = 2; n <= 4 && i + n <= toks.length; n++) {
      const part = toks.slice(i, i + n);
      if (!part.every((t) => DIGITISH.test(t))) break;
      const joined = part.join("");
      if (joined.length !== 4 || joined.replace(/\D/g, "").length < 2) continue;
      const y = +joined.replace(/[OoDd]/g, "0").replace(/[Il|]/g, "1").replace(/S/g, "5").replace(/B/g, "8").replace(/[Zz]/g, "2");
      if (y >= 1950 && y <= now) found.push(y);
    }
  }
  if (!found.length) return null;
  const count = {}; found.forEach((y) => (count[y] = (count[y] || 0) + 1));
  return found.sort((a, b) => count[b] - count[a] || b - a)[0];
}

function matchLabel(raw) {
  const text = norm(raw), tokens = text.split(" ").filter(Boolean);
  const score = {}, why = {};
  for (const [phrases, region, w] of PLACES) for (const p of phrases) {
    const hit = findPhrase(text, tokens, p);
    if (hit) { score[region] = (score[region] || 0) + w; (why[region] ||= []).push(p); }
  }
  const has = (k) => GRAPES[k].some((g) => findPhrase(text, tokens, g));
  const g = Object.fromEntries(Object.keys(GRAPES).map((k) => [k, has(k)]));
  const moveFamily = (family, target) => {
    const total = family.reduce((a, r) => a + (score[r] || 0), 0);
    if (!total) return;
    const ev = family.flatMap((r) => why[r] || []);
    family.forEach((r) => { delete score[r]; delete why[r]; });
    score[target] = total + 1; why[target] = ev;
  };
  // California charts are by grape, so the grape decides which chart.
  if (CAL.some((r) => score[r])) {
    const t = g.chardonnay ? "ca_chardonnay" : g.pinot ? "ca_pinot" : g.zin ? "ca_zinfandel" : g.rhone ? "ca_rhone"
      : g.merlot && !g.cab ? "ca_merlot" : g.cab ? "napa" : CAL.reduce((a, r) => ((score[r] || 0) > (score[a] || 0) ? r : a), "napa");
    moveFamily(CAL, t);
  }
  // Burgundy: white or red, then Côte de Nuits or Côte de Beaune.
  if (BURG.some((r) => score[r])) {
    const white = (g.chardonnay || g.white || score.burgundy_white) && !g.red && !g.pinot;
    moveFamily(BURG, white ? "burgundy_white" : (score.burgundy_beaune || 0) > (score.burgundy || 0) ? "burgundy_beaune" : "burgundy");
  }
  // Loire: three charts by grape.
  if (LOIRE.some((r) => score[r])) {
    const pick = g.cabfranc ? "loire_cabfranc" : g.chenin ? "loire_chenin" : g.sauv ? "loire_sauvignon"
      : LOIRE.reduce((a, r) => ((score[r] || 0) > (score[a] || 0) ? r : a), "loire_sauvignon");
    moveFamily(LOIRE, pick);
  }
  const ranked = Object.entries(score).sort((a, b) => b[1] - a[1]).map(([region, s]) => ({ region, score: s, why: [...new Set(why[region])] }));
  return {
    candidates: ranked.slice(0, 3),
    vintage: findVintage(raw),
    // Only the explicit marks: "Non-Vintage", "Multi-Vintage", "NV", "N.V." (not a stray "N v" from OCR noise).
    nonVintage: /\b(non vintage|multi vintage)\b/.test(text) || /(^|[^\w.])(NV|N\.V\.?)(?![\w])/.test(raw),
  };
}

window.Scanner = { MAX_PHOTOS, readLabel, inspectImage, matchLabel, ScanError, LIMITS, claudeReader, serverStatus, signIn, signOut };
