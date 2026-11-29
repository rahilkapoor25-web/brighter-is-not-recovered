// Builds slides/UCS532_P05_slides.pptx from results/tables/*.csv and results/figures/fig_examples.jpg,
// so every number on the slides is identical to the report tables.
// Usage (from repo root):  npm install pptxgenjs sharp  &&  node slides/make_slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");

const ROOT = path.join(__dirname, "..");
const T = (f) => path.join(ROOT, "results", "tables", f);
const REPO = "github.com/rahilkapoor25-web/brighter-is-not-recovered";

// ---------- data (quote-aware CSV reader) ----------
function parseLine(line) {
  const out = []; let cur = "", q = false;
  for (const ch of line) {
    if (ch === '"') q = !q;
    else if (ch === "," && !q) { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur); return out;
}
function readCsv(file) {
  const [head, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = parseLine(head);
  return rows.map((r) => { const v = parseLine(r); return Object.fromEntries(keys.map((k, i) => [k, v[i]])); });
}
const by = (rows, key) => Object.fromEntries(rows.map((r) => [r[key], r]));
const main = by(readCsv(T("test_main_table.csv")), "arm");
const objs = by(readCsv(T("test_object_counts.csv")), "arm");
const dark = by(readCsv(T("test_by_darkness.csv")), "ratio");
const con = by(readCsv(T("test_extra_contrasts.csv")), "contrast");
const AP = (a) => Number(main[a].box_AP);
const GC = (a) => Number(main[a].GC);
const sgn = (x, d = 1) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const C = (k) => Number(con[k].dAP);
const gap = Number(main["gap(N-A)"].box_AP);
const ratios = ["10x", "20x", "30x", "40x", "50x", "100x"];
const dZ = (r) => Number(dark[r].Z) - Number(dark[r].A);

// ---------- design ----------
const NIGHT = "141A2E", INK = "1E2433", LAMP = "F2B134", LAMP_D = "C98A12", MIST = "8FA3BF",
  PAPER = "F3F5F9", LINE = "D5DAE3", WHITE = "FFFFFF", SOFT = "5B6478", RED = "C8553D", PALE = "C9D2E0";
const THEME = {
  name: "Night and Lamp", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "000000", lt1: WHITE, dk2: NIGHT, lt2: PAPER, accent1: NIGHT, accent2: LAMP, accent3: MIST,
    accent4: SOFT, accent5: RED, accent6: PALE, hlink: "2E5AAC", folHlink: "6B4E9B" },
};
const BODY = 24; // course rule: 24 pt or larger

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Brighter Is Not Recovered";
pres.author = "Rahil Kapoor";
pres.subject = "UCS532 Computer Vision, Problem P05";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

pres.defineSlideMaster({
  title: "Title Dark", background: { color: NIGHT },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.1, w: 6.4, h: 2.5,
    fontFace: "Cambria", fontSize: 54, bold: true, color: WHITE, valign: "bottom", align: "left", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "Content", background: { color: WHITE },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 1.05,
    fontFace: "Cambria", fontSize: 32, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } }],
  slideNumber: { x: 12.45, y: 7.0, w: 0.6, h: 0.35, fontSize: 14, color: MIST, align: "right" },
});
pres.defineSlideMaster({
  title: "Closing Dark", background: { color: NIGHT },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 1.05,
    fontFace: "Cambria", fontSize: 36, bold: true, color: WHITE, valign: "middle", align: "left", margin: 0 }, text: "" } }],
});

// ---------- helpers ----------
const txt = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, fontFace: "Calibri", fontSize: BODY, color: INK,
  valign: "top", ...o });
const box = (s, o) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { rectRadius: 0.12, ...o });
const arrow = (s, x, y, w, h, o = {}) => s.addShape(pres.shapes.LINE, { x, y, w, h,
  line: { color: SOFT, width: 1.75, endArrowType: o.noHead ? undefined : "triangle", dashType: o.dash ? "dash" : "solid" } });
function badge(s, label, x, y, d, fill, color) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  txt(s, label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, color, fontSize: BODY });
}
function photo(s, file, x, y, w, h, label) {
  s.addImage({ path: file, x, y, w, h });
  if (label) {
    box(s, { x: x + 0.15, y: y + h - 0.7, w: Math.min(w - 0.3, 0.3 + label.length * 0.155), h: 0.55,
      fill: { color: NIGHT, transparency: 15 }, line: { color: NIGHT, transparency: 15 } });
    txt(s, label, { x: x + 0.27, y: y + h - 0.7, w: w - 0.5, h: 0.55, valign: "middle", color: WHITE, fontSize: BODY });
  }
}
function card(s, x, y, w, h, fill = PAPER) { box(s, { x, y, w, h, fill: { color: fill }, line: { color: fill } }); }
const chartBase = {
  catAxisLabelFontSize: BODY, catAxisLabelColor: INK, catAxisLabelFontFace: "Calibri",
  dataLabelFontSize: BODY, dataLabelFontFace: "Calibri", dataLabelColor: INK,
  valGridLine: { style: "none" }, catGridLine: { style: "none" }, valAxisHidden: true,
  catAxisLineShow: false, showLegend: false,
};

async function crops() {
  // fig_examples.jpg = 3 rows (monitor, cafe, cars) x 4 cols (Dark, Zero-DCE++, matched gamma, Normal)
  const src = path.join(ROOT, "results", "figures", "fig_examples.jpg");
  const xs = [23, 467, 911, 1356], ys = [104, 488, 873], W = 422, H = 281;
  const dir = path.join(__dirname, "build"); fs.mkdirSync(dir, { recursive: true });
  const out = {};
  for (const [name, r, c] of [["car_dark", 2, 0], ["car_z", 2, 1], ["tv_z", 0, 1], ["tv_mz", 0, 2]]) {
    out[name] = path.join(dir, name + ".png");
    await sharp(src).extract({ left: xs[c] + 1, top: ys[r] + 1, width: W - 2, height: H - 2 }).png().toFile(out[name]);
  }
  return out;
}

(async () => {
  const P = await crops();
  let s;

  // 1. Title
  pres.addSection({ title: "Question and method" });
  s = pres.addSlide({ masterName: "Title Dark", sectionTitle: "Question and method" });
  s.addText("Brighter Is Not Recovered", { placeholder: "title" });
  txt(s, "How much of a frozen detector's dark-to-normal accuracy gap do low-light enhancers close?",
    { x: 0.7, y: 3.85, w: 6.4, h: 1.3, color: MIST });
  txt(s, [{ text: "Rahil Kapoor · 1024170352", options: { color: LAMP, bold: true, breakLine: true } },
    { text: "UCS532 Computer Vision · Problem P05", options: { color: MIST } }], { x: 0.7, y: 5.55, w: 6.4, h: 1.0 });
  photo(s, P.car_dark, 7.75, 0.4, 5.0, 3.33, "Dark input");
  photo(s, P.car_z, 7.75, 3.95, 5.0, 3.33, "Zero-DCE++");
  s.addNotes("The same street at night, before and after enhancement. It clearly looks better. The project asks whether the detector actually finds more objects.");

  // 2. Question
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Question and method" });
  s.addText("Enhancers are judged by eye, not by the detector", { placeholder: "title" });
  txt(s, "Low light means few photons, faded colour and heavy noise, so COCO-trained detectors miss objects. Enhancers make the photo look better. Does the detector see more?",
    { x: 0.6, y: 1.6, w: 12.1, h: 1.3, color: SOFT });
  const rq = [["1", "How much?", "Share of the dark-to-normal AP gap each method closes"],
    ["2", "Beyond brightness?", "Each enhancer vs a gamma curve with the same mean brightness"],
    ["3", "Which objects?", "Objects recovered, objects lost, and extra false boxes"]];
  rq.forEach(([n, h, b], i) => {
    const x = 0.6 + i * 4.12;
    card(s, x, 3.2, 3.85, 3.3);
    badge(s, n, x + 0.3, 3.5, 0.7, NIGHT, WHITE);
    txt(s, h, { x: x + 1.15, y: 3.5, w: 2.55, h: 0.7, valign: "middle", bold: true, fontFace: "Cambria" });
    txt(s, b, { x: x + 0.3, y: 4.45, w: 3.3, h: 1.8 });
  });
  s.addNotes("RQ1 measures how much, RQ2 asks why, RQ3 looks at individual objects and errors.");

  // 3. Method pipeline
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Question and method" });
  s.addText("Only the input changes: one frozen detector sees every version", { placeholder: "title" });
  box(s, { x: 0.6, y: 3.0, w: 2.3, h: 1.2, fill: { color: NIGHT }, line: { color: NIGHT } });
  txt(s, "Dark photo", { x: 0.6, y: 3.0, w: 2.3, h: 1.2, align: "center", valign: "middle", bold: true, color: WHITE });
  const armsY = [1.6, 2.6, 3.6, 4.6];
  const armTxt = [["A", "Untouched"], ["G", "Global gamma, γ = 0.7"], ["Z S E", "Three enhancers"], ["M", "Matched gamma (control)"]];
  arrow(s, 2.9, 3.6, 0.45, 0, { noHead: true });
  arrow(s, 3.35, armsY[0] + 0.4, 0, armsY[3] - armsY[0], { noHead: true });
  armsY.forEach((y, i) => {
    arrow(s, 3.35, y + 0.4, 0.35, 0);
    const hi = i === 3;
    box(s, { x: 3.7, y, w: 4.45, h: 0.8, fill: { color: hi ? "FDF3DC" : PAPER }, line: { color: hi ? LAMP : PAPER, width: hi ? 2 : 1 } });
    txt(s, [{ text: armTxt[i][0] + "   ", options: { bold: true, color: hi ? LAMP_D : NIGHT } }, { text: armTxt[i][1] }],
      { x: 3.9, y, w: 4.2, h: 0.8, valign: "middle" });
    arrow(s, 8.15, y + 0.4, 0.45, 0);
  });
  arrow(s, 1.75, 4.2, 0, 1.8, { noHead: true, dash: true });
  arrow(s, 1.75, 6.0, 1.95, 0, { dash: true });
  box(s, { x: 3.7, y: 5.6, w: 4.45, h: 0.8, fill: { color: WHITE }, line: { color: MIST, width: 1.5 } });
  txt(s, [{ text: "N   ", options: { bold: true, color: NIGHT } }, { text: "Normal photo (ceiling)" }],
    { x: 3.9, y: 5.6, w: 4.2, h: 0.8, valign: "middle" });
  arrow(s, 8.15, 6.0, 0.45, 0);
  txt(s, "same scene", { x: 1.9, y: 6.05, w: 1.8, h: 0.5, color: SOFT });
  box(s, { x: 8.6, y: 1.6, w: 2.2, h: 4.8, fill: { color: NIGHT }, line: { color: NIGHT } });
  txt(s, [{ text: "Frozen", options: { bold: true, color: WHITE, breakLine: true } },
    { text: "Mask R-CNN", options: { bold: true, color: WHITE, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "COCO weights,", options: { color: MIST, breakLine: true } }, { text: "never retrained", options: { color: MIST } }],
  { x: 8.65, y: 1.6, w: 2.1, h: 4.8, align: "center", valign: "middle" });
  arrow(s, 10.8, 4.0, 0.35, 0);
  card(s, 11.15, 3.2, 1.6, 1.6);
  txt(s, [{ text: "Box AP", options: { bold: true, breakLine: true } }, { text: "+ 95% CI", options: { color: SOFT } }],
    { x: 11.15, y: 3.2, w: 1.6, h: 1.6, align: "center", valign: "middle" });
  txt(s, "604 test pairs (LIS) · settings tuned on 300 dev pairs, frozen before one test run",
    { x: 0.6, y: 6.7, w: 12.1, h: 0.55, color: SOFT });
  s.addNotes("Matched gamma has exactly the same mean brightness as each enhancer's output, so it separates 'brighter' from 'better'. The normal photo is the best achievable score.");

  // 4. The gap
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("In the dark, the frozen detector loses half its accuracy", { placeholder: "title" });
  const stats = [[AP("A").toFixed(1), "box AP on dark photos", INK], [AP("N").toFixed(1), "box AP on lit photos", INK],
    [gap.toFixed(1), "AP gap to recover", LAMP_D]];
  stats.forEach(([v, l, c], i) => {
    const x = 0.6 + i * 4.12;
    card(s, x, 1.7, 3.85, 2.7, i === 2 ? "FDF3DC" : PAPER);
    txt(s, v, { x, y: 1.9, w: 3.85, h: 1.5, align: "center", valign: "middle", fontFace: "Cambria", fontSize: 72, bold: true, color: c });
    txt(s, l, { x, y: 3.45, w: 3.85, h: 0.7, align: "center", valign: "middle" });
  });
  txt(s, [{ text: "Same scenes, same frozen detector: only the lighting differs.", options: { breakLine: true } },
    { text: `Check: our dark AP is ${(AP("A") - 22.8).toFixed(1)} above the LIS paper's 22.8, inside the ±5 check.`, options: { breakLine: true } },
    { text: `Gap closure GC = (AP of method − ${AP("A").toFixed(1)}) ÷ ${gap.toFixed(1)}`, options: { bold: true } }],
  { x: 0.6, y: 4.8, w: 12.1, h: 2.2, paraSpaceAfter: 10 });
  s.addNotes("Gap closure 0 means no help, 1 means as good as the lit photo.");

  // 5. RQ1: gap closure
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("The best enhancers close about a third of the gap", { placeholder: "title" });
  const gcArms = [["G", "Global gamma"], ["E", "EnlightenGAN"], ["Z", "Zero-DCE++"], ["S", "SCI"]];
  s.addChart(pres.charts.BAR, [{ name: "Gap closed (%)", labels: gcArms.map((a) => a[1]),
    values: gcArms.map((a) => Math.round(GC(a[0]) * 1000) / 10) }], {
    ...chartBase, x: 0.5, y: 1.55, w: 7.6, h: 5.5, barDir: "bar", barGapWidthPct: 45,
    chartColors: [MIST, NIGHT, NIGHT, NIGHT], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: '0"%"', valAxisMinVal: 0, valAxisMaxVal: 42,
  });
  card(s, 8.5, 1.65, 4.25, 5.3);
  txt(s, [
    { text: "H1: not supported", options: { bold: true, color: LAMP_D, fontFace: "Cambria", breakLine: true } },
    { text: `We predicted every method would close under 25%. Zero-DCE++ and SCI are above 25% with their whole 95% interval.`, options: { breakLine: true } },
    { text: `Even the best leaves two thirds of the gap.`, options: { bold: true } },
  ], { x: 8.8, y: 1.9, w: 3.7, h: 4.9, paraSpaceAfter: 14 });
  s.addNotes(`GC: gamma ${GC("G")}, EnlightenGAN ${GC("E")}, Zero-DCE++ ${GC("Z")}, SCI ${GC("S")}. EnlightenGAN and gamma intervals cross 0.25, so H1 is inconclusive for them.`);

  // 6. RQ2: beyond brightness
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Enhancers beat matched gamma, but are only ~2 AP above a tuned gamma", { placeholder: "title" });
  const enh = [["Z", "Zero-DCE++"], ["S", "SCI"], ["E", "EnlightenGAN"]];
  s.addChart(pres.charts.BAR, [
    { name: "Matched gamma", labels: enh.map((a) => a[1]), values: enh.map((a) => AP("M_" + a[0])) },
    { name: "Tuned gamma (G)", labels: enh.map((a) => a[1]), values: enh.map(() => AP("G")) },
    { name: "Enhancer", labels: enh.map((a) => a[1]), values: enh.map((a) => AP(a[0])) },
  ], {
    ...chartBase, x: 0.5, y: 1.5, w: 7.8, h: 5.6, barDir: "col", barGapWidthPct: 60,
    chartColors: [PALE, MIST, NIGHT], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisMaxVal: 38, showLegend: true, legendPos: "t", legendFontSize: BODY, legendFontFace: "Calibri",
    legendColor: INK,
  });
  card(s, 8.6, 1.65, 4.15, 5.3);
  txt(s, [
    { text: "H2: not supported", options: { bold: true, color: LAMP_D, fontFace: "Cambria", breakLine: true } },
    { text: "All three beat their matched gamma by more than 1 AP.", options: { breakLine: true } },
    { text: "But matched gamma is a weak control: it scores below the tuned gamma.", options: { breakLine: true } },
    { text: `vs tuned gamma: Zero-DCE++ ${sgn(C("Z - G"))}, SCI ${sgn(C("S - G"))}, EnlightenGAN ${sgn(C("E - G"))} AP`, options: { bold: true } },
  ], { x: 8.85, y: 1.85, w: 3.7, h: 5.0, paraSpaceAfter: 12 });
  s.addNotes(`Box AP. L(m): Zero-DCE++ ${main.Z.L}, SCI ${main.S.L}, EnlightenGAN ${main.E.L}. EnlightenGAN vs tuned gamma: ${C("E - G")} [${con["E - G"].lo95}, ${con["E - G"].hi95}], not distinguishable. This comparison is exploratory.`);

  // 7. RQ3: objects
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Enhancers recover about 400 objects, but add false boxes", { placeholder: "title" });
  const oa = [["G", "Gamma"], ["Z", "Zero-DCE++"], ["S", "SCI"], ["E", "EnlightenGAN"]];
  s.addChart(pres.charts.BAR, [
    { name: "Recovered", labels: oa.map((a) => a[1]), values: oa.map((a) => Number(objs[a[0]].recovered)) },
    { name: "Lost", labels: oa.map((a) => a[1]), values: oa.map((a) => Number(objs[a[0]].lost)) },
  ], {
    ...chartBase, x: 0.5, y: 1.5, w: 7.6, h: 4.3, barDir: "col", barGapWidthPct: 50,
    chartColors: [NIGHT, RED], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0",
    valAxisMinVal: 0, valAxisMaxVal: 520, showLegend: true, legendPos: "t", legendFontSize: BODY, legendFontFace: "Calibri", legendColor: INK,
  });
  const fp = ["Z", "S", "E"].map((a) => Number(objs[a].dFP_per_image));
  txt(s, [{ text: `+${Math.min(...fp).toFixed(1)} to +${Math.max(...fp).toFixed(1)} `, options: { bold: true, color: RED } },
    { text: `unmatched boxes per image (gamma +${Number(objs.G.dFP_per_image).toFixed(1)}): H3 supported` }],
  { x: 0.6, y: 6.0, w: 7.5, h: 1.1 });
  photo(s, P.tv_z, 8.45, 1.55, 4.3, 2.86, "Zero-DCE++: TV found");
  photo(s, P.tv_mz, 8.45, 4.55, 4.3, 2.86, "Matched γ: TV lost");
  s.addNotes(`Counted at score threshold 0.6 on ${objs.Z.objects} labelled objects. Matched gamma for EnlightenGAN loses more objects (${objs.M_E.lost}) than it recovers (${objs.M_E.recovered}): the steep curve amplifies noise, as in the lower photo.`);

  // 8. Darkness slices
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Enhancement helps most in the darkest scenes, but most of the gap remains", { placeholder: "title" });
  const lab = ratios.map((r) => r.replace("x", "×"));
  s.addChart(pres.charts.LINE, [
    { name: "Normal", labels: lab, values: ratios.map((r) => Number(dark[r].N)) },
    { name: "Zero-DCE++", labels: lab, values: ratios.map((r) => Number(dark[r].Z)) },
    { name: "Gamma", labels: lab, values: ratios.map((r) => Number(dark[r].G)) },
    { name: "Dark", labels: lab, values: ratios.map((r) => Number(dark[r].A)) },
  ], {
    ...chartBase, x: 0.5, y: 1.5, w: 8.0, h: 5.6, chartColors: [NIGHT, LAMP_D, MIST, SOFT], lineSize: 3, lineDataSymbolSize: 9,
    valAxisHidden: false, valAxisLabelFontSize: BODY, valAxisLabelColor: SOFT, valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 20,
    valGridLine: { color: "E5E7EB", size: 0.75 }, showValue: false, showLegend: true, legendPos: "b", legendFontSize: BODY,
    legendFontFace: "Calibri", legendColor: INK, showValAxisTitle: true, valAxisTitle: "Box AP", valAxisTitleFontSize: BODY,
    valAxisTitleColor: SOFT, showCatAxisTitle: true, catAxisTitle: "Darker →", catAxisTitleFontSize: BODY, catAxisTitleColor: SOFT,
  });
  card(s, 8.85, 1.65, 3.9, 5.3);
  txt(s, sgn(dZ("10x")), { x: 9.1, y: 1.8, w: 3.4, h: 0.95, fontFace: "Cambria", fontSize: 48, bold: true, color: SOFT });
  txt(s, "Zero-DCE++ gain at 10×", { x: 9.1, y: 2.75, w: 3.4, h: 0.55 });
  txt(s, sgn(dZ("100x")), { x: 9.1, y: 3.45, w: 3.4, h: 0.95, fontFace: "Cambria", fontSize: 48, bold: true, color: LAMP_D });
  txt(s, "Zero-DCE++ gain at 100×", { x: 9.1, y: 4.4, w: 3.4, h: 0.55 });
  txt(s, `At 100×: ${Number(dark["100x"].Z).toFixed(1)} vs ${Number(dark["100x"].N).toFixed(1)} lit, so about ¾ of the gap is left`,
    { x: 9.1, y: 5.15, w: 3.4, h: 1.7, bold: true });
  s.addNotes("Exposure ratio = how much less light the dark photo got. Same detections, re-scored per LIS subset.");

  // 9. Ablation and extension
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Details matter: SCI's weight file does, a classical denoiser doesn't help", { placeholder: "title" });
  const sw = [["S_easy", "easy"], ["S_medium", "medium"], ["S_difficult", "difficult"]];
  s.addChart(pres.charts.BAR, [{ name: "SCI box AP", labels: sw.map((a) => a[1]), values: sw.map((a) => AP(a[0])) }], {
    ...chartBase, x: 0.5, y: 1.5, w: 6.0, h: 4.2, barDir: "col", barGapWidthPct: 55, chartColors: [MIST, NIGHT, MIST],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 38,
  });
  txt(s, `SCI box AP by weight file. Medium was chosen on dev; easy scores ${C("S_medium - S_easy").toFixed(1)} AP lower.`,
    { x: 0.6, y: 5.85, w: 6.0, h: 1.2, color: SOFT });
  card(s, 7.1, 1.65, 5.65, 5.3);
  txt(s, `${sgn(C("E1 - Z"), 2)} AP`, { x: 7.4, y: 1.95, w: 5.1, h: 1.3, fontFace: "Cambria", fontSize: 60, bold: true, color: LAMP_D });
  txt(s, [
    { text: `Zero-DCE++ + NL-means denoising vs Zero-DCE++ alone (95% CI ${sgn(Number(con["E1 - Z"].lo95), 2)} to ${sgn(Number(con["E1 - Z"].hi95), 2)})`, options: { breakLine: true } },
    { text: "The LIS paper's denoiser gain was not reproduced; stronger denoising was worse on dev.", options: { color: SOFT } },
  ], { x: 7.4, y: 3.4, w: 5.1, h: 3.4, paraSpaceAfter: 14 });
  s.addNotes("Reporting the dev-chosen SCI weight, not the best test value, avoids picking by test results.");

  // 10. Takeaways
  pres.addSection({ title: "Wrap-up" });
  s = pres.addSlide({ masterName: "Closing Dark", sectionTitle: "Wrap-up" });
  s.addText("Takeaways", { placeholder: "title" });
  const col = (x, head, items, hc) => {
    txt(s, head, { x, y: 1.6, w: 5.8, h: 0.6, bold: true, color: hc, fontFace: "Cambria" });
    txt(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
      { x, y: 2.35, w: 5.8, h: 3.9, color: WHITE, paraSpaceAfter: 14 });
  };
  col(0.6, "What we found", [
    "Enhancers close at most a third of the gap",
    "Most of their gain is reachable with one tuned gamma",
    `They add up to ${Math.max(...fp).toFixed(1)} false boxes per image`,
  ], LAMP);
  col(6.9, "Limitations", [
    "Matched gamma matches mean brightness only: a weak control",
    "One threshold (τ = 0.6), one frozen detector",
    "Dark = JPEG, lit = PNG; 604 of 669 pairs public",
  ], MIST);
  txt(s, REPO, { x: 0.6, y: 6.6, w: 12.1, h: 0.55, color: LAMP });
  s.addNotes("Code, logs and every number: the GitHub repository. Offline demo: demo/run_demo.py.");

  const out = path.join(__dirname, "UCS532_P05_slides.pptx");
  await pres.writeFile({ fileName: out });
  try {
    const skill = process.env.PPTX_SKILL;
    if (skill) { const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js")); await applyTheme(out, THEME); }
  } catch (e) { console.warn("theme not applied:", e.message); }
  console.log("wrote", out);
})();
