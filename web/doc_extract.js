"use strict";
// Zero-dependency local document text extractor for PDF, DOCX, XLSX, and PPTX.
// Works in modern browsers and Node.js (v18+) using built-in DecompressionStream.
(function (root) {
  const MAX_DOC_BYTES = 20 * 1024 * 1024;
  const MAX_UNZIP_BYTES = 32 * 1024 * 1024;
  const MAX_OUT_CHARS = 512 * 1024;
  const MAX_SCANNED_IMAGES = 6;
  const MAX_RAW_BMP_BYTES = 12 * 1024 * 1024;
  const DOC_EXTS = new Set(["pdf", "docx", "xlsx", "pptx"]);
  const tdUtf8 = new TextDecoder("utf-8", { fatal: false });
  const tdLatin1 = new TextDecoder("latin1");

  function bytesToBase64(bytes) {
    if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
      return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
    }
    let bin = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, Math.min(i + step, bytes.length)));
    }
    return btoa(bin);
  }

  function encodeRgbToBmp(pixels, width, height, channels) {
    const rowStride = ((width * 3) + 3) & ~3;
    const pixelSize = rowStride * height;
    const fileSize = 54 + pixelSize;
    if (fileSize > MAX_RAW_BMP_BYTES) return null;
    const out = new Uint8Array(fileSize);
    const dv = new DataView(out.buffer);
    out[0] = 0x42; out[1] = 0x4d; // "BM"
    dv.setUint32(2, fileSize, true);
    dv.setUint32(10, 54, true);
    dv.setUint32(14, 40, true); // BITMAPINFOHEADER
    dv.setInt32(18, width, true);
    dv.setInt32(22, -height, true); // top-down
    dv.setUint16(26, 1, true);
    dv.setUint16(28, 24, true);
    dv.setUint32(34, pixelSize, true);
    for (let y = 0; y < height; y++) {
      const srcRow = y * width * channels;
      const dstRow = 54 + y * rowStride;
      if (channels === 3) {
        for (let x = 0; x < width; x++) {
          const s = srcRow + x * 3;
          const d = dstRow + x * 3;
          out[d] = pixels[s + 2];
          out[d + 1] = pixels[s + 1];
          out[d + 2] = pixels[s];
        }
      } else {
        for (let x = 0; x < width; x++) {
          const v = pixels[srcRow + x];
          const d = dstRow + x * 3;
          out[d] = v; out[d + 1] = v; out[d + 2] = v;
        }
      }
    }
    return out;
  }

  function parsePdfInt(dict, key) {
    const m = new RegExp(`\\/${key}\\s+(\\d+)`).exec(dict);
    return m ? parseInt(m[1], 10) : 0;
  }

  async function extractPdfImageXObject(dict, rawBytes) {
    if (!/\/Subtype\s*\/Image\b/.test(dict)) return null;
    if (/\/ImageMask\s+true\b/.test(dict)) return null;
    const width = parsePdfInt(dict, "Width");
    const height = parsePdfInt(dict, "Height");
    if (width < 48 || height < 48 || width > 10000 || height > 10000) return null;

    // 1. Embedded JPEG (/DCTDecode)
    if (/\/DCTDecode\b/.test(dict)) {
      let start = 0;
      const limit = Math.min(rawBytes.length - 2, 64);
      while (start < limit && !(rawBytes[start] === 0xff && rawBytes[start + 1] === 0xd8)) start++;
      if (start + 2 >= rawBytes.length || rawBytes[start] !== 0xff || rawBytes[start + 1] !== 0xd8) return null;
      const jpg = start === 0 ? rawBytes : rawBytes.subarray(start);
      if (jpg.byteLength < 64) return null;
      return {
        ext: "jpg",
        width,
        height,
        bytes: jpg.byteLength,
        dataUrl: "data:image/jpeg;base64," + bytesToBase64(jpg),
      };
    }

    // 2. Uncompressed or FlateDecode 8-bit RGB / Grayscale
    const bpc = parsePdfInt(dict, "BitsPerComponent") || 8;
    if (bpc !== 8) return null;
    if (/\/Predictor\s+(?!1\b)\d+/.test(dict)) return null;
    let channels = 0;
    if (/\/DeviceRGB\b/.test(dict)) channels = 3;
    else if (/\/DeviceGray\b/.test(dict)) channels = 1;
    else return null;

    let pixels = null;
    if (/\/FlateDecode\b/.test(dict)) {
      try { pixels = await inflateBytes(rawBytes, "deflate"); }
      catch {
        try { pixels = await inflateBytes(rawBytes, "deflate-raw"); }
        catch { return null; }
      }
    } else if (!/\/Filter\b/.test(dict)) {
      pixels = rawBytes;
    } else {
      return null;
    }
    const expected = width * height * channels;
    if (!pixels || pixels.byteLength < expected) return null;
    const bmp = encodeRgbToBmp(pixels, width, height, channels);
    if (!bmp) return null;
    return {
      ext: "bmp",
      width,
      height,
      bytes: bmp.byteLength,
      dataUrl: "data:image/bmp;base64," + bytesToBase64(bmp),
    };
  }

  async function inflateBytes(bytes, format) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("DecompressionStream unavailable");
    }
    const ds = new DecompressionStream(format);
    const writer = ds.writable.getWriter();
    const writeP = writer.write(bytes).then(() => writer.close()).catch(() => {});
    const reader = ds.readable.getReader();
    const chunks = [];
    let total = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        total += value.byteLength;
        if (total > MAX_UNZIP_BYTES) throw new Error("Decompressed stream too large");
        chunks.push(value);
      }
    } finally {
      await writeP;
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.byteLength; }
    return out;
  }

  function u16(b, o) { return b[o] | (b[o + 1] << 8); }
  function u32(b, o) { return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0; }

  async function unzip(buf) {
    const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    let eocd = -1;
    const minOff = Math.max(0, b.length - 65557);
    for (let i = b.length - 22; i >= minOff; i--) {
      if (b[i] === 0x50 && b[i + 1] === 0x4b && b[i + 2] === 0x05 && b[i + 3] === 0x06) {
        eocd = i; break;
      }
    }
    if (eocd < 0) throw new Error("Invalid ZIP archive");
    const cdSize = u32(b, eocd + 12);
    const cdOff = u32(b, eocd + 16);
    const entries = new Map();
    let pos = cdOff;
    const cdEnd = Math.min(b.length, cdOff + cdSize);
    let totalOut = 0;
    while (pos + 46 <= cdEnd) {
      if (u32(b, pos) !== 0x02014b50) break;
      const method = u16(b, pos + 10);
      const compSize = u32(b, pos + 20);
      const nameLen = u16(b, pos + 28);
      const extraLen = u16(b, pos + 30);
      const cmtLen = u16(b, pos + 32);
      const locOff = u32(b, pos + 42);
      const name = tdUtf8.decode(b.subarray(pos + 46, pos + 46 + nameLen));
      pos += 46 + nameLen + extraLen + cmtLen;
      if (name.endsWith("/") || !name.endsWith(".xml")) continue;
      if (locOff + 30 > b.length || u32(b, locOff) !== 0x04034b50) continue;
      const lNameLen = u16(b, locOff + 26);
      const lExtraLen = u16(b, locOff + 28);
      const dataStart = locOff + 30 + lNameLen + lExtraLen;
      const slice = b.subarray(dataStart, dataStart + compSize);
      let raw;
      if (method === 0) raw = slice;
      else if (method === 8) raw = await inflateBytes(slice, "deflate-raw");
      else continue;
      totalOut += raw.byteLength;
      if (totalOut > MAX_UNZIP_BYTES) throw new Error("Archive exceeds safety limit");
      entries.set(name, tdUtf8.decode(raw));
    }
    return entries;
  }

  function decodeXml(s) {
    return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|amp|lt|gt|quot|apos);/g, (_, e) => {
      if (e === "amp") return "&";
      if (e === "lt") return "<";
      if (e === "gt") return ">";
      if (e === "quot") return "\"";
      if (e === "apos") return "'";
      if (e[0] === "#") {
        const cp = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
        return Number.isFinite(cp) ? String.fromCodePoint(cp) : "";
      }
      return _;
    });
  }

  function extractDocxXml(xml) {
    const out = [];
    // Split body into top-level tables and paragraphs in document order
    const blockRe = /<w:tbl\b[^>]*>[\s\S]*?<\/w:tbl>|<w:p\b[^>]*>[\s\S]*?<\/w:p>/g;
    const paraText = pXml => {
      let s = "";
      const tokRe = /<w:t\b[^>]*>([\s\S]*?)<\/w:t>|<w:tab\b[^>]*\/>|<w:br\b[^>]*\/>/g;
      let m;
      while ((m = tokRe.exec(pXml))) {
        if (m[1] !== undefined) s += decodeXml(m[1]);
        else if (m[0].startsWith("<w:tab")) s += "\t";
        else s += "\n";
      }
      return s.trim();
    };
    let bm;
    while ((bm = blockRe.exec(xml))) {
      const blk = bm[0];
      if (blk.startsWith("<w:tbl")) {
        const rows = [];
        const trRe = /<w:tr\b[^>]*>([\s\S]*?)<\/w:tr>/g;
        let rm;
        while ((rm = trRe.exec(blk))) {
          const cells = [];
          const tcRe = /<w:tc\b[^>]*>([\s\S]*?)<\/w:tc>/g;
          let cm;
          while ((cm = tcRe.exec(rm[1]))) {
            const parts = [];
            const pRe = /<w:p\b[^>]*>[\s\S]*?<\/w:p>/g;
            let pm;
            while ((pm = pRe.exec(cm[1]))) {
              const t = paraText(pm[0]);
              if (t) parts.push(t.replace(/\n+/g, " "));
            }
            cells.push(parts.join(" ").replace(/\|/g, "\\|"));
          }
          if (cells.length) rows.push(cells);
        }
        if (rows.length) {
          const cols = Math.max(...rows.map(r => r.length));
          const norm = r => { while (r.length < cols) r.push(""); return "| " + r.join(" | ") + " |"; };
          out.push(norm(rows[0]));
          out.push("| " + Array(cols).fill("---").join(" | ") + " |");
          for (let i = 1; i < rows.length; i++) out.push(norm(rows[i]));
        }
      } else {
        const t = paraText(blk);
        if (t) out.push(t);
      }
    }
    return out.join("\n\n");
  }

  async function extractDocx(buf) {
    const files = await unzip(buf);
    const doc = files.get("word/document.xml");
    if (!doc) throw new Error("Missing word/document.xml");
    const text = extractDocxXml(doc);
    return { text, meta: "DOCX" };
  }

  function colToIndex(ref) {
    const m = /^([A-Z]+)/i.exec(ref || "");
    if (!m) return -1;
    let idx = 0;
    for (const ch of m[1].toUpperCase()) idx = idx * 26 + (ch.charCodeAt(0) - 64);
    return idx - 1;
  }

  async function extractXlsx(buf) {
    const files = await unzip(buf);
    const shared = [];
    const ssXml = files.get("xl/sharedStrings.xml");
    if (ssXml) {
      const siRe = /<si\b[^>]*>([\s\S]*?)<\/si>/g;
      let sm;
      while ((sm = siRe.exec(ssXml))) {
        let s = "";
        const tRe = /<t\b[^>]*>([\s\S]*?)<\/t>/g;
        let tm;
        while ((tm = tRe.exec(sm[1]))) s += decodeXml(tm[1]);
        shared.push(s);
      }
    }
    const sheetNames = [];
    const wbXml = files.get("xl/workbook.xml");
    if (wbXml) {
      const shRe = /<sheet\b[^>]*name="([^"]+)"/g;
      let shm;
      while ((shm = shRe.exec(wbXml))) sheetNames.push(decodeXml(shm[1]));
    }
    const sheets = [...files.keys()]
      .filter(k => /^xl\/worksheets\/sheet\d+\.xml$/i.test(k))
      .sort((a, b) => parseInt(a.match(/(\d+)/)[1], 10) - parseInt(b.match(/(\d+)/)[1], 10));
    if (!sheets.length) throw new Error("No worksheets found");
    const sections = [];
    sheets.forEach((key, idx) => {
      const xml = files.get(key);
      const rows = [];
      const rowRe = /<row\b[^>]*>([\s\S]*?)<\/row>/g;
      let rm;
      while ((rm = rowRe.exec(xml))) {
        const vals = [];
        const cellRe = /<c\b([^>]*)>([\s\S]*?)<\/c>/g;
        let cm;
        while ((cm = cellRe.exec(rm[1]))) {
          const attrs = cm[1], inner = cm[2];
          const refM = /\br="([^"]+)"/.exec(attrs);
          const typeM = /\bt="([^"]+)"/.exec(attrs);
          const cIdx = refM ? colToIndex(refM[1]) : vals.length;
          let val = "";
          if (typeM && typeM[1] === "inlineStr") {
            const tRe = /<t\b[^>]*>([\s\S]*?)<\/t>/g;
            let tm;
            while ((tm = tRe.exec(inner))) val += decodeXml(tm[1]);
          } else {
            const vM = /<v\b[^>]*>([\s\S]*?)<\/v>/.exec(inner);
            if (vM) {
              const raw = decodeXml(vM[1]);
              if (typeM && typeM[1] === "s") val = shared[parseInt(raw, 10)] ?? raw;
              else if (typeM && typeM[1] === "b") val = raw === "1" ? "TRUE" : "FALSE";
              else val = raw;
            }
          }
          if (cIdx >= 0 && cIdx < 256) {
            while (vals.length < cIdx) vals.push("");
            vals[cIdx] = val.replace(/\r?\n/g, " ").replace(/\|/g, "\\|").trim();
          }
        }
        if (vals.some(Boolean)) rows.push(vals);
      }
      if (!rows.length) return;
      const title = sheetNames[idx] || `Sheet ${idx + 1}`;
      const cols = Math.max(...rows.map(r => r.length));
      const fmt = r => { while (r.length < cols) r.push(""); return "| " + r.join(" | ") + " |"; };
      const lines = [`## ${title}`, fmt(rows[0]), "| " + Array(cols).fill("---").join(" | ") + " |"];
      for (let i = 1; i < rows.length; i++) lines.push(fmt(rows[i]));
      sections.push(lines.join("\n"));
    });
    return { text: sections.join("\n\n"), meta: `${sheets.length}s` };
  }

  async function extractPptx(buf) {
    const files = await unzip(buf);
    const slides = [...files.keys()]
      .filter(k => /^ppt\/slides\/slide\d+\.xml$/i.test(k))
      .sort((a, b) => parseInt(a.match(/(\d+)/)[1], 10) - parseInt(b.match(/(\d+)/)[1], 10));
    if (!slides.length) throw new Error("No slides found");
    const sections = [];
    slides.forEach((key, idx) => {
      const xml = files.get(key);
      const lines = [];
      const pRe = /<a:p\b[^>]*>([\s\S]*?)<\/a:p>/g;
      let pm;
      while ((pm = pRe.exec(xml))) {
        let s = "";
        const tRe = /<a:t\b[^>]*>([\s\S]*?)<\/a:t>/g;
        let tm;
        while ((tm = tRe.exec(pm[1]))) s += decodeXml(tm[1]);
        if (s.trim()) lines.push(s.trim());
      }
      if (lines.length) sections.push(`## Slide ${idx + 1}\n` + lines.join("\n"));
    });
    return { text: sections.join("\n\n"), meta: `${slides.length}p` };
  }

  // --- Lightweight PDF text extractor (FlateDecode + ToUnicode CMap + BT/ET) ---
  function hexToUtf16(hex) {
    const clean = hex.replace(/\s+/g, "");
    let s = "";
    for (let i = 0; i + 3 < clean.length; i += 4) {
      s += String.fromCharCode(parseInt(clean.slice(i, i + 4), 16));
    }
    return s;
  }

  function parseCMap(text, cmap) {
    const charRe = /beginbfchar\s*([\s\S]*?)endbfchar/g;
    let m;
    while ((m = charRe.exec(text))) {
      const pairRe = /<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>/g;
      let pm;
      while ((pm = pairRe.exec(m[1]))) {
        const k = pm[1].toUpperCase();
        const v = pm[2].length >= 4 ? hexToUtf16(pm[2]) : String.fromCharCode(parseInt(pm[2], 16));
        cmap.set(k, v);
      }
    }
    const rangeRe = /beginbfrange\s*([\s\S]*?)endbfrange/g;
    while ((m = rangeRe.exec(text))) {
      const lineRe = /<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*(?:<([0-9a-fA-F]+)>|\[([\s\S]*?)\])/g;
      let lm;
      while ((lm = lineRe.exec(m[1]))) {
        const start = parseInt(lm[1], 16), end = parseInt(lm[2], 16);
        const width = lm[1].length;
        if (end < start || end - start > 4096) continue;
        if (lm[3]) {
          let dst = parseInt(lm[3], 16);
          for (let c = start; c <= end; c++, dst++) {
            cmap.set(c.toString(16).toUpperCase().padStart(width, "0"), String.fromCodePoint(dst));
          }
        } else if (lm[4]) {
          const arr = [...lm[4].matchAll(/<([0-9a-fA-F]+)>/g)].map(x => x[1]);
          for (let i = 0; i < arr.length && start + i <= end; i++) {
            const k = (start + i).toString(16).toUpperCase().padStart(width, "0");
            cmap.set(k, arr[i].length >= 4 ? hexToUtf16(arr[i]) : String.fromCharCode(parseInt(arr[i], 16)));
          }
        }
      }
    }
  }

  function decodePdfLiteral(raw) {
    const bytes = [];
    for (let i = 0; i < raw.length; i++) {
      const ch = raw.charCodeAt(i);
      if (ch === 92 && i + 1 < raw.length) {
        const n = raw[++i];
        if (n === "n") bytes.push(10);
        else if (n === "r") bytes.push(13);
        else if (n === "t") bytes.push(9);
        else if (n === "b") bytes.push(8);
        else if (n === "f") bytes.push(12);
        else if (n === "\r" || n === "\n") { if (n === "\r" && raw[i + 1] === "\n") i++; }
        else if (n >= "0" && n <= "7") {
          let oct = n;
          if (raw[i + 1] >= "0" && raw[i + 1] <= "7") oct += raw[++i];
          if (raw[i + 1] >= "0" && raw[i + 1] <= "7") oct += raw[++i];
          bytes.push(parseInt(oct, 8) & 0xff);
        } else bytes.push(n.charCodeAt(0) & 0xff);
      } else {
        bytes.push(ch & 0xff);
      }
    }
    if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
      let s = "";
      for (let i = 2; i + 1 < bytes.length; i += 2) s += String.fromCharCode((bytes[i] << 8) | bytes[i + 1]);
      return s;
    }
    return tdLatin1.decode(new Uint8Array(bytes));
  }

  function decodePdfHex(hex, cmap) {
    const clean = hex.replace(/\s+/g, "").toUpperCase();
    if (!clean) return "";
    if (clean.startsWith("FEFF") && clean.length >= 8) return hexToUtf16(clean.slice(4));
    if (cmap.size) {
      let out = "", matched = 0;
      for (let i = 0; i + 3 < clean.length; i += 4) {
        const k4 = clean.slice(i, i + 4);
        if (cmap.has(k4)) { out += cmap.get(k4); matched++; }
        else {
          const k2a = k4.slice(0, 2), k2b = k4.slice(2, 4);
          if (cmap.has(k2a)) { out += cmap.get(k2a); matched++; }
          if (cmap.has(k2b)) { out += cmap.get(k2b); matched++; }
        }
      }
      if (matched > 0) return out;
    }
    let s = "";
    for (let i = 0; i + 1 < clean.length; i += 2) {
      const code = parseInt(clean.slice(i, i + 2), 16);
      if (code >= 32 || code === 9 || code === 10) s += String.fromCharCode(code);
    }
    return s;
  }

  function extractPdfTextOps(streamStr, cmap) {
    const chunks = [];
    const btRe = /\bBT\b([\s\S]*?)\bET\b/g;
    let bm;
    while ((bm = btRe.exec(streamStr))) {
      const body = bm[1];
      let line = "";
      let i = 0;
      const pushLine = () => { if (line.trim()) chunks.push(line.trim()); line = ""; };
      while (i < body.length) {
        const c = body[i];
        if (c === "(") {
          let depth = 1, raw = "";
          i++;
          while (i < body.length && depth > 0) {
            if (body[i] === "\\" && i + 1 < body.length) { raw += body[i] + body[i + 1]; i += 2; continue; }
            if (body[i] === "(") depth++;
            else if (body[i] === ")") { depth--; if (depth === 0) { i++; break; } }
            raw += body[i++];
          }
          line += decodePdfLiteral(raw);
        } else if (c === "<" && body[i + 1] !== "<") {
          const end = body.indexOf(">", i + 1);
          if (end < 0) break;
          line += decodePdfHex(body.slice(i + 1, end), cmap);
          i = end + 1;
        } else if (c === "[") {
          i++;
          while (i < body.length && body[i] !== "]") {
            if (body[i] === "(") {
              let depth = 1, raw = "";
              i++;
              while (i < body.length && depth > 0) {
                if (body[i] === "\\" && i + 1 < body.length) { raw += body[i] + body[i + 1]; i += 2; continue; }
                if (body[i] === "(") depth++;
                else if (body[i] === ")") { depth--; if (depth === 0) { i++; break; } }
                raw += body[i++];
              }
              line += decodePdfLiteral(raw);
            } else if (body[i] === "<" && body[i + 1] !== "<") {
              const end = body.indexOf(">", i + 1);
              if (end < 0) break;
              line += decodePdfHex(body.slice(i + 1, end), cmap);
              i = end + 1;
            } else {
              const numM = /^-?\d+(?:\.\d+)?/.exec(body.slice(i));
              if (numM) {
                if (parseFloat(numM[0]) < -180 && line && !line.endsWith(" ")) line += " ";
                i += numM[0].length;
              } else i++;
            }
          }
          if (body[i] === "]") i++;
        } else {
          const opM = /^(?:T\*|Td|TD|Tm)\b/.exec(body.slice(i));
          if (opM) {
            if (line.trim()) pushLine();
            i += opM[0].length;
          } else i++;
        }
      }
      pushLine();
    }
    return chunks.join("\n");
  }

  async function extractPdf(buf, name = "document.pdf") {
    const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    const latin = tdLatin1.decode(b);
    if (!latin.slice(0, 1024).includes("%PDF-")) throw new Error("Invalid PDF header");
    const pageMatches = latin.match(/\/Type\s*\/Page\b(?!s)/g);
    const pages = pageMatches ? pageMatches.length : 1;
    const streams = [];
    const imageCandidates = [];
    const cmap = new Map();
    const re = /<<([\s\S]*?)>>\s*stream\r?\n/g;
    let m;
    while ((m = re.exec(latin))) {
      const dict = m[1];
      const start = m.index + m[0].length;
      const endIdx = latin.indexOf("endstream", start);
      if (endIdx < 0) break;
      let rawEnd = endIdx;
      if (b[rawEnd - 1] === 10) rawEnd--;
      if (b[rawEnd - 1] === 13) rawEnd--;
      const rawBytes = b.subarray(start, Math.max(start, rawEnd));
      if (/\/Subtype\s*\/Image\b/.test(dict)) {
        imageCandidates.push({ dict, rawBytes });
        continue;
      }
      let decodedStr = "";
      if (/\/FlateDecode\b/.test(dict)) {
        try {
          const out = await inflateBytes(rawBytes, "deflate");
          decodedStr = tdLatin1.decode(out);
        } catch {
          try {
            const out = await inflateBytes(rawBytes, "deflate-raw");
            decodedStr = tdLatin1.decode(out);
          } catch { continue; }
        }
      } else if (!/\/Filter\b/.test(dict)) {
        decodedStr = tdLatin1.decode(rawBytes);
      } else {
        continue;
      }
      if (decodedStr.includes("beginbfchar") || decodedStr.includes("beginbfrange")) {
        parseCMap(decodedStr, cmap);
      } else if (decodedStr.includes("BT") && decodedStr.includes("ET")) {
        streams.push(decodedStr);
      }
    }
    const parts = [];
    for (const s of streams) {
      const t = extractPdfTextOps(s, cmap).trim();
      if (t) parts.push(t);
    }
    const text = parts.join("\n\n").replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
    if (!text) {
      const base = name.replace(/\.pdf$/i, "") || "scan";
      const scannedImages = [];
      let scannedTotal = 0;
      for (const cand of imageCandidates) {
        const img = await extractPdfImageXObject(cand.dict, cand.rawBytes);
        if (!img) continue;
        scannedTotal++;
        if (scannedImages.length < MAX_SCANNED_IMAGES) {
          scannedImages.push({
            name: `${base}-p${scannedTotal}.${img.ext}`,
            dataUrl: img.dataUrl,
            width: img.width,
            height: img.height,
            bytes: img.bytes,
            meta: `${img.width}×${img.height}`,
          });
        }
      }
      if (scannedImages.length) {
        return { text: "", meta: `${pages}p`, scannedImages, scannedTotal };
      }
      return { text: "", meta: `${pages}p`, error: "no_text" };
    }
    return { text, meta: `${pages}p` };
  }

  async function extractDocument(name, buffer) {
    const ext = (name.split(".").pop() || "").toLowerCase();
    if (!DOC_EXTS.has(ext)) throw new Error("Unsupported document format");
    if (buffer.byteLength > MAX_DOC_BYTES) throw new Error("Document exceeds 20 MB limit");
    let res;
    if (ext === "docx") res = await extractDocx(buffer);
    else if (ext === "xlsx") res = await extractXlsx(buffer);
    else if (ext === "pptx") res = await extractPptx(buffer);
    else res = await extractPdf(buffer, name);
    let truncated = false;
    if (res.text.length > MAX_OUT_CHARS) {
      res.text = res.text.slice(0, MAX_OUT_CHARS) + "\n…[truncated]";
      truncated = true;
    }
    return { ...res, ext, truncated };
  }

  const api = { DOC_EXTS, MAX_DOC_BYTES, MAX_OUT_CHARS, MAX_SCANNED_IMAGES, extractDocument };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.OmegaDocExtract = api;
})(typeof globalThis !== "undefined" ? globalThis : window);
