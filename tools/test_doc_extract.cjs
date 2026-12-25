// Self-contained Node.js test for web/doc_extract.js (PDF, DOCX, XLSX, PPTX).
const assert = require("node:assert/strict");
const zlib = require("node:zlib");
const { extractDocument } = require("../web/doc_extract.js");

function makeZip(entries) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const [name, content, compress = true] of entries) {
    const nameBuf = Buffer.from(name, "utf8");
    const raw = Buffer.from(content, "utf8");
    const comp = compress ? zlib.deflateRawSync(raw) : raw;
    const method = compress ? 8 : 0;
    const loc = Buffer.alloc(30 + nameBuf.length);
    loc.writeUInt32LE(0x04034b50, 0);
    loc.writeUInt16LE(20, 4);
    loc.writeUInt16LE(method, 8);
    loc.writeUInt32LE(comp.length, 18);
    loc.writeUInt32LE(raw.length, 22);
    loc.writeUInt16LE(nameBuf.length, 26);
    nameBuf.copy(loc, 30);
    locals.push(loc, comp);

    const cd = Buffer.alloc(46 + nameBuf.length);
    cd.writeUInt32LE(0x02014b50, 0);
    cd.writeUInt16LE(20, 4);
    cd.writeUInt16LE(20, 6);
    cd.writeUInt16LE(method, 10);
    cd.writeUInt32LE(comp.length, 20);
    cd.writeUInt32LE(raw.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    cd.writeUInt32LE(offset, 42);
    nameBuf.copy(cd, 46);
    centrals.push(cd);
    offset += loc.length + comp.length;
  }
  const cdBuf = Buffer.concat(centrals);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, cdBuf, eocd]);
}

function makePdf(streams) {
  const parts = [Buffer.from("%PDF-1.7\n1 0 obj << /Type /Page >> endobj\n", "latin1")];
  let idx = 2;
  for (const { dict, body, flate } of streams) {
    const data = flate ? zlib.deflateSync(Buffer.from(body, "latin1")) : Buffer.from(body, "latin1");
    parts.push(Buffer.from(`${idx++} 0 obj << ${dict} /Length ${data.length} >>\nstream\n`, "latin1"));
    parts.push(data);
    parts.push(Buffer.from("\nendstream\nendobj\n", "latin1"));
  }
  parts.push(Buffer.from("%%EOF\n", "latin1"));
  return Buffer.concat(parts);
}

(async () => {
  // 1. DOCX (paragraph + table + XML entities + Japanese)
  const docx = makeZip([
    ["word/document.xml",
      `<w:document><w:body>` +
      `<w:p><w:r><w:t>Hello &amp; こんにちは</w:t></w:r></w:p>` +
      `<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Model</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Speed</w:t></w:r></w:p></w:tc></w:tr>` +
      `<w:tr><w:tc><w:p><w:r><w:t>Qwen4</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>4682</w:t></w:r></w:p></w:tc></w:tr></w:tbl>` +
      `</w:body></w:document>`]
  ]);
  const rDocx = await extractDocument("spec.docx", docx);
  assert.match(rDocx.text, /Hello & こんにちは/);
  assert.match(rDocx.text, /\| Model \| Speed \|/);
  assert.match(rDocx.text, /\| Qwen4 \| 4682 \|/);

  // 2. XLSX (sharedStrings + workbook sheet name + inlineStr)
  const xlsx = makeZip([
    ["xl/workbook.xml", `<workbook><sheets><sheet name="Benchmarks" sheetId="1"/></sheets></workbook>`],
    ["xl/sharedStrings.xml", `<sst><si><t>Task</t></si><si><t>tok/s</t></si><si><t>gen_512</t></si></sst>`],
    ["xl/worksheets/sheet1.xml",
      `<worksheet><sheetData>` +
      `<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>` +
      `<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>160.1</v></c></row>` +
      `</sheetData></worksheet>`]
  ]);
  const rXlsx = await extractDocument("results.xlsx", xlsx);
  assert.match(rXlsx.text, /## Benchmarks/);
  assert.match(rXlsx.text, /\| Task \| tok\/s \|/);
  assert.match(rXlsx.text, /\| gen_512 \| 160\.1 \|/);
  assert.equal(rXlsx.meta, "1s");

  // 3. PPTX (ordered slides)
  const pptx = makeZip([
    ["ppt/slides/slide2.xml", `<p:sld><a:p><a:r><a:t>Second slide</a:t></a:r></a:p></p:sld>`],
    ["ppt/slides/slide1.xml", `<p:sld><a:p><a:r><a:t>First slide 日本語</a:t></a:r></a:p></p:sld>`]
  ]);
  const rPptx = await extractDocument("deck.pptx", pptx);
  assert(rPptx.text.indexOf("First slide 日本語") < rPptx.text.indexOf("Second slide"));
  assert.equal(rPptx.meta, "2p");

  // 4. PDF (FlateDecode + English literal + Japanese ToUnicode CMap)
  const cmap = `begincmap\n2 beginbfchar\n<0001> <65E5>\n<0002> <672C>\nendbfchar\nendcmap`;
  const pageStream = `BT /F1 12 Tf (OmegaHIP PDF Test) Tj T* <00010002> Tj ET`;
  const pdf = makePdf([
    { dict: "/Filter /FlateDecode", body: cmap, flate: true },
    { dict: "/Filter /FlateDecode", body: pageStream, flate: true },
  ]);
  const rPdf = await extractDocument("report.pdf", pdf);
  assert.match(rPdf.text, /OmegaHIP PDF Test/);
  assert.match(rPdf.text, /日本/);
  assert.equal(rPdf.meta, "1p");

  // 5. Image-only PDF without decodable image XObject returns no_text
  const imgPdf = makePdf([{ dict: "/Subtype /Image", body: "binary", flate: false }]);
  const rEmpty = await extractDocument("scan.pdf", imgPdf);
  assert.equal(rEmpty.error, "no_text");

  // 6. Scanned PDF with embedded JPEG (/DCTDecode) auto-extracts page image for Vision OCR
  const fakeJpeg = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(128, 0x42), Buffer.from([0xff, 0xd9])]);
  const jpgPdf = makePdf([
    { dict: "/Type /XObject /Subtype /Image /Width 640 /Height 480 /Filter /DCTDecode /ColorSpace /DeviceRGB /BitsPerComponent 8", body: fakeJpeg.toString("latin1"), flate: false }
  ]);
  const rScanJpg = await extractDocument("invoice_scan.pdf", jpgPdf);
  assert.equal(rScanJpg.error, undefined);
  assert.equal(rScanJpg.scannedImages.length, 1);
  assert.equal(rScanJpg.scannedImages[0].name, "invoice_scan-p1.jpg");
  assert.equal(rScanJpg.scannedImages[0].meta, "640×480");
  assert(rScanJpg.scannedImages[0].dataUrl.startsWith("data:image/jpeg;base64,"));

  // 7. Scanned PDF with FlateDecode RGB XObject auto-encodes BMP for Vision OCR
  const rawRgb = Buffer.alloc(64 * 48 * 3, 0x7f);
  const flatePdf = makePdf([
    { dict: "/Type /XObject /Subtype /Image /Width 64 /Height 48 /Filter /FlateDecode /ColorSpace /DeviceRGB /BitsPerComponent 8", body: rawRgb.toString("latin1"), flate: true }
  ]);
  const rScanBmp = await extractDocument("receipt_rgb.pdf", flatePdf);
  assert.equal(rScanBmp.error, undefined);
  assert.equal(rScanBmp.scannedImages.length, 1);
  assert.equal(rScanBmp.scannedImages[0].name, "receipt_rgb-p1.bmp");
  assert(rScanBmp.scannedImages[0].dataUrl.startsWith("data:image/bmp;base64,"));
  const bmpBytes = Buffer.from(rScanBmp.scannedImages[0].dataUrl.slice("data:image/bmp;base64,".length), "base64");
  assert.equal(bmpBytes[0], 0x42);
  assert.equal(bmpBytes[1], 0x4d);

  console.log("DOCX, XLSX, PPTX, PDF (FlateDecode + Japanese CMap), and scanned-PDF Vision OCR tests OK");
})();
