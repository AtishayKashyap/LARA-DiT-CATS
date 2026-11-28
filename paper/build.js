// Builds the LARA-DiT manuscript (.docx) from content.js + refs.js.  Usage: node build.js <out.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, ImageRun, Footer, PageNumber, TabStopType, LevelFormat, PageBreak,
} = require("docx");
const C = require("./content");
const REFS = require("./refs");

const FONT = "Times New Roman", SZ = 21; // 10.5 pt body
const CONTENT_W = 9638;                  // A4 with 2 cm margins, DXA

// ---- citation numbering by first appearance -----------------------------------------------
const order = [];
const walk = (s) => (s.match(/\[@[^\]]+\]/g) || []).forEach((m) =>
  m.slice(2, -1).split(/,\s*@?/).forEach((k) => { if (!order.includes(k)) order.push(k); }));
const allText = (b) => [b.p, b.h1, b.h2, ...(b.bullets || []), ...(b.numbered || []),
  ...(b.table ? [b.table.caption, ...b.table.header, ...b.table.rows.flat()] : []),
  b.fig && b.fig.caption].filter(Boolean);
[...C.body, ...C.appendix].forEach((b) => allText(b).forEach(walk));
order.forEach((k) => { if (!REFS[k]) throw new Error("missing ref " + k); });
const num = (k) => order.indexOf(k) + 1;
const cite = (s) => s.replace(/\[@([^\]]+)\]/g, (_, g) =>
  "[" + g.split(/,\s*@?/).map(num).sort((a, b) => a - b).join("], [") + "]");

// ---- inline markup -> runs -----------------------------------------------------------------
// x_k / x_{abc} -> subscript, x^{abc} -> superscript, \_ -> literal underscore
function scripts(text, style) {
  const out = [];
  const re = /\\_|_\{([^}]*)\}|_([A-Za-z0-9θ]+)|\^\{([^}]*)\}/g;
  let last = 0, m;
  const push = (t, extra = {}) => t && out.push(new TextRun({ text: t, font: FONT, size: SZ, ...style, ...extra }));
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    if (m[0] === "\\_") push("_");
    else if (m[3] !== undefined) push(m[3], { superScript: true });
    else push(m[1] ?? m[2], { subScript: true });
    last = re.lastIndex;
  }
  push(text.slice(last));
  return out;
}
function runs(text, base = {}) {
  const out = [];
  // ⟦...⟧ = text that must be written or checked once results exist: highlighted so it cannot slip through
  cite(text).split(/(⟦[^⟧]*⟧|\*\*[^*]+\*\*|\*[^*]+\*)/).forEach((part) => {
    if (!part) return;
    if (part.startsWith("⟦")) out.push(...scripts(part, { highlight: "yellow", ...base }));
    else if (part.startsWith("**")) out.push(...scripts(part.slice(2, -2), { bold: true, ...base }));
    else if (part.startsWith("*")) out.push(...scripts(part.slice(1, -1), { italics: true, ...base }));
    else out.push(...scripts(part, base));
  });
  return out;
}
const para = (text, opt = {}) => new Paragraph({
  children: runs(text, opt.run), alignment: opt.align ?? AlignmentType.JUSTIFIED,
  spacing: { after: opt.after ?? 120, line: 276 }, indent: opt.indent, keepNext: opt.keepNext, ...opt.extra,
});

// ---- block renderers ---------------------------------------------------------------------
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(t) {
  const sum = t.widths.reduce((a, b) => a + b, 0);
  if (sum !== CONTENT_W) throw new Error(`table widths ${sum} != ${CONTENT_W}: ${t.caption.slice(0, 30)}`);
  const cell = (txt, i, head) => new TableCell({
    width: { size: t.widths[i], type: WidthType.DXA }, borders,
    shading: head ? { fill: "E8EEF6", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ children: runs(txt, head ? { size: 17, bold: true } : { size: 17 }), spacing: { after: 0, line: 240 } })],
  });
  return [
    para(t.caption, { align: AlignmentType.LEFT, run: { size: 18 }, after: 80, keepNext: true }),
    new Table({
      width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: t.widths,
      rows: [new TableRow({ tableHeader: true, children: t.header.map((h, i) => cell(h, i, true)) }),
        ...t.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false)) }))],
    }),
    new Paragraph({ children: [], spacing: { after: 120 } }),
  ];
}

function figure(f) {
  const file = path.resolve(__dirname, f.path);
  if (!fs.existsSync(file)) return [para(`⟦Figure pending — ${path.basename(file).replace(/_/g, "\\_")} is drawn once results arrive.⟧`, { align: AlignmentType.CENTER, keepNext: true }), para(f.caption, { run: { size: 18 }, after: 200 })];
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG IHDR
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: f.width, height: Math.round(f.width * h / w) } })] }),
    para(f.caption, { run: { size: 18 }, after: 200 }),
  ];
}

function algo(a) {
  const lines = [new Paragraph({ children: runs("**" + a.title + "**", { size: 19 }), spacing: { after: 60 } }),
    ...a.lines.map((l) => new Paragraph({ children: [new TextRun({ text: l, font: "Consolas", size: 17 })], spacing: { after: 0 } }))];
  return [new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA }, borders,
      shading: { fill: "F6F6F3", type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 100, bottom: 100, left: 160, right: 160 }, children: lines })] })],
  }), new Paragraph({ children: [], spacing: { after: 120 } })];
}

function block(b) {
  if (b.h1) return [new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.h1), spacing: { before: 240, after: 120 }, keepNext: true })];
  if (b.h1nonum) return [new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.h1nonum), spacing: { before: 240, after: 120 }, keepNext: true })];
  if (b.h2) return [new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.h2), spacing: { before: 180, after: 80 }, keepNext: true })];
  if (b.p) return [para(b.p)];
  if (b.bullets) return b.bullets.map((t) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 } }));
  if (b.numbered) return b.numbered.map((t) => new Paragraph({ children: runs(t), numbering: { reference: "num", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 } }));
  if (b.eq) return [new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: CONTENT_W / 2 }, { type: TabStopType.RIGHT, position: CONTENT_W }],
    spacing: { before: 60, after: 120 },
    children: [new TextRun({ text: "\t", font: FONT, size: SZ }), ...scripts(b.eq, { font: "Cambria Math", italics: true }), new TextRun({ text: `\t(${b.n})`, font: FONT, size: SZ })] })];
  if (b.table) return table(b.table);
  if (b.fig) return figure(b.fig);
  if (b.algo) return algo(b.algo);
  throw new Error("unknown block " + JSON.stringify(b).slice(0, 80));
}

// ---- front matter ------------------------------------------------------------------------
const front = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: C.title, bold: true, font: FONT, size: 32 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: C.authors, font: FONT, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: C.affiliation, italics: true, font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 280 }, children: [new TextRun({ text: C.supervisor, font: FONT, size: 20 })] }),
  new Paragraph({ spacing: { after: 120, line: 264 }, alignment: AlignmentType.JUSTIFIED, indent: { left: 360, right: 360 },
    children: [new TextRun({ text: "Abstract—", bold: true, italics: true, font: FONT, size: 19 }), ...runs(C.abstract, { size: 19, bold: true })] }),
  new Paragraph({ spacing: { after: 240 }, alignment: AlignmentType.JUSTIFIED, indent: { left: 360, right: 360 },
    children: [new TextRun({ text: "Index Terms—", bold: true, italics: true, font: FONT, size: 19 }), new TextRun({ text: C.keywords + ".", font: FONT, size: 19, bold: true })] }),
];

const refsBlock = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs("References"), spacing: { before: 240, after: 120 } }),
  ...order.map((k, i) => new Paragraph({
    children: [new TextRun({ text: `[${i + 1}]`, font: FONT, size: 18 }), new TextRun({ text: "\t" + REFS[k], font: FONT, size: 18 })],
    tabStops: [{ type: TabStopType.LEFT, position: 520 }], indent: { left: 520, hanging: 520 }, spacing: { after: 60 }, alignment: AlignmentType.LEFT })),
];

const doc = new Document({
  creator: C.authors, title: C.title,
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 24, bold: true, font: FONT }, paragraph: { outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 22, bold: true, italics: true, font: FONT }, paragraph: { outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: [
      ...front, ...C.body.flatMap(block), ...refsBlock,
      new Paragraph({ children: [new PageBreak()] }), ...C.appendix.flatMap(block),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(process.argv[2] || "out.docx", buf);
  console.log(`wrote ${process.argv[2]} — ${order.length} references cited`);
});
