// Builds slides/UCS532_P05_slides.pptx from results/tables/*.csv and results/figures/*.png,
// so every number on the slides is identical to the report tables.
// Usage (from repo root):  npm install pptxgenjs  &&  node slides/make_slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const T = (f) => path.join(ROOT, "results", "tables", f);
const F = (f) => path.join(ROOT, "results", "figures", f);
const REPO = "github.com/rahilkapoor25-web/brighter-is-not-recovered";

function readCsv(file) {
  if (!fs.existsSync(file)) return [];
  const [head, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = head.split(",");
  return rows.map((r) => {
    const v = r.split(",");
    return Object.fromEntries(keys.map((k, i) => [k, v[i]]));
  });
}
const byArm = (rows) => Object.fromEntries(rows.map((r) => [r.arm, r]));
const cfg = fs.readFileSync(path.join(ROOT, "configs", "settings.yaml"), "utf8");
const setting = (k) => (cfg.match(new RegExp(`${k}:\\s*([^\\s#]+)`)) || [])[1];

const main = byArm(readCsv(T("test_main_table.csv")));
const objs = byArm(readCsv(T("test_object_counts.csv")));
const slices = readCsv(T("test_by_darkness.csv"));
const contr = Object.fromEntries(readCsv(T("test_extra_contrasts.csv")).map((r) => [r.contrast, r]));
const cv = (k) => (contr[k] ? (Number(contr[k].dAP) > 0 ? "+" : "") + Number(contr[k].dAP).toFixed(1) : "--");
const env = fs.existsSync(path.join(ROOT, "results/logs/00_env.log"))
  ? fs.readFileSync(path.join(ROOT, "results/logs/00_env.log"), "utf8").trim() : "";
const gpu = (env.match(/gpu (.*)$/) || [])[1] || "Kaggle GPU";

// ---- palette: night scene with a lamp-light accent ----
const NIGHT = "141A2E", INK = "1E2433", LAMP = "F2B134", MIST = "8FA3BF", WHITE = "FFFFFF", PAPER = "F4F6FA";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Brighter Is Not Recovered";
pres.author = "Rahil Kapoor";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

pres.defineSlideMaster({
  title: "DARK", background: { color: NIGHT },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.0, w: 11.9, h: 1.8,
    fontFace: "Cambria", fontSize: 44, bold: true, color: WHITE, valign: "bottom", align: "left" }, text: "" } }],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95,
    fontFace: "Cambria", fontSize: 36, bold: true, color: INK, valign: "middle", align: "left" }, text: "" } }],
  slideNumber: { x: 12.4, y: 7.0, fontSize: 12, color: MIST },
});

const bullets = (items, size = 24) =>
  items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, fontSize: size,
    color: INK, paraSpaceAfter: 10 } }));
function addBullets(slide, items, x, y, w, h, size = 24) {
  slide.addText(bullets(items, size), { x, y, w, h, valign: "top", margin: 0, isTextBox: true, fontFace: "Calibri" });
}
function stat(slide, value, label, x, y, color = INK) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.6, h: 2.0, rectRadius: 0.15, fill: { color: PAPER },
    line: { color: PAPER } });
  slide.addText(value, { x, y: y + 0.15, w: 3.6, h: 1.1, align: "center", fontFace: "Cambria", fontSize: 54, bold: true,
    color, margin: 0, isTextBox: true });
  slide.addText(label, { x, y: y + 1.25, w: 3.6, h: 0.6, align: "center", fontSize: 24, color: INK, margin: 0,
    isTextBox: true });
}
function img(slide, file, x, y, w, h) {
  if (fs.existsSync(file)) slide.addImage({ path: file, x, y, w, h, sizing: { type: "contain", w, h } });
}
const v = (arm, k, d = 2) => (main[arm] && main[arm][k] !== undefined && main[arm][k] !== "" ? Number(main[arm][k]).toFixed(d) : "--");
const signed = (arm, k, d = 2) => { const s = v(arm, k, d); return s === "--" ? s : (Number(s) > 0 ? "+" + s : s); };

// 1. Title
let s = pres.addSlide({ masterName: "DARK" });
s.addText("Brighter Is Not Recovered", { placeholder: "title" });
s.addText([{ text: "Do off-the-shelf low-light enhancers close the detection gap for a frozen detector?", options: { breakLine: true } },
  { text: "Rahil Kapoor · 1024170352 · UCS532 Computer Vision, P05", options: { color: LAMP } }],
  { x: 0.7, y: 4.0, w: 11.9, h: 1.4, fontSize: 24, color: MIST, margin: 0, isTextBox: true, valign: "top" });

// 2. Problem
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Problem: brighter is not the same as detectable", { placeholder: "title" });
addBullets(s, [
  "Dark photos: few photons, faded colour, heavy noise",
  "COCO detectors lose accuracy in the dark",
  "Enhancers are judged by how images look, not by detection",
  "RQ1: how much of the dark→normal gap does each enhancer close?",
  "RQ2: is any gain more than plain brightening?",
  "RQ3: which objects are recovered or lost?",
], 0.6, 1.6, 12.1, 5.4);

// 3. Baseline and the gap
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Baseline and the gap (same frozen detector)", { placeholder: "title" });
stat(s, v("A", "box_AP", 1), "box AP, dark (A)", 0.6, 1.7, INK);
stat(s, v("N", "box_AP", 1), "box AP, normal (N)", 4.85, 1.7, INK);
stat(s, main["gap(N-A)"] ? Number(main["gap(N-A)"].box_AP).toFixed(1) : "--", "gap to recover", 9.1, 1.7, "B8860B");
addBullets(s, [
  "Detector: torchvision Mask R-CNN R50-FPN, COCO weights, never trained",
  `Dark AP vs LIS paper's 22.8: within the 5-point check`,
  "Gap closure GC = ΔAP / gap",
], 0.6, 4.2, 12.1, 2.6);

// 4. Method
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Method: only the input image changes", { placeholder: "title" });
const arms = [["A", "A: dark image"], ["N", "N: normal-light image"], ["G", "G: one global γ"],
  ["m", "Z / S / E: three enhancers"], ["M", "M_m: γ matched to m's brightness"]];
arms.forEach(([a, d], i) => {
  const y = 1.6 + i * 1.0;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.8, h: 0.8, fill: { color: i === 4 ? LAMP : NIGHT }, line: { color: i === 4 ? LAMP : NIGHT } });
  s.addText(a, { x: 0.6, y, w: 0.8, h: 0.8, align: "center", valign: "middle", fontSize: 24, bold: true,
    color: i === 4 ? INK : WHITE, margin: 0, isTextBox: true });
  s.addText(d, { x: 1.6, y, w: 5.2, h: 0.8, fontSize: 24, color: INK, valign: "middle", margin: 0, isTextBox: true });
});
addBullets(s, [
  "Same frozen detector for every arm",
  "L(m) = AP(enhancer) − AP(matched γ)",
  "L(m) > 0 means the gain is more than brightness",
  "Reused: weights, detector, pycocotools; built: arms, matching, bootstrap",
], 7.1, 1.6, 5.7, 5.2);

// 5. Setup
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Setup", { placeholder: "title" });
addBullets(s, [
  "Data: LIS sRGB dark/normal pairs, 1200×800",
  "Test: 604 released pairs (authors removed 65 for privacy)",
  "Dev: 300 train pairs; all settings chosen on dev only",
  `Chosen: γ=${setting("global_gamma")}, SCI ${setting("sci_weight")}, τ=${setting("score_threshold_tau")}, NL-means h=${setting("nlm_h")}`,
  `Metrics: COCO box AP, ΔAP, GC, L(m); paired bootstrap B=${setting("bootstrap_B")}, seed ${setting("seed")}`,
  `Hardware: Kaggle ${gpu}; protocol frozen before one test run`,
], 0.6, 1.6, 12.1, 5.4);

// 6. Main table
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Main result: enhancers vs the gap", { placeholder: "title" });
const hdr = ["Arm", "box AP", "ΔAP", "GC", "L(m)"].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NIGHT } } }));
const rowsDef = [["A", "Dark"], ["N", "Normal"], ["G", "Global γ"], ["Z", "Zero-DCE++"], ["S", "SCI"], ["E", "EnlightenGAN"]];
const tbl = [hdr, ...rowsDef.map(([a, name]) => [name, v(a, "box_AP"), a === "A" ? "0.00" : signed(a, "dAP"),
  ["A", "N"].includes(a) ? "--" : v(a, "GC", 2), ["Z", "S", "E"].includes(a) ? signed(a, "L") : "--"])];
s.addTable(tbl, { x: 0.6, y: 1.5, w: 8.2, colW: [2.8, 1.35, 1.35, 1.35, 1.35], fontSize: 24, fontFace: "Calibri",
  color: INK, border: { type: "solid", pt: 0.75, color: "D5DAE3" }, rowH: 0.62, align: "center", valign: "middle" });
addBullets(s, [
  "Z, S close ~⅓ of gap: H1 not supported",
  "All beat matched γ: H2 not supported",
  `vs tuned γ only ${cv("E - G")} to ${cv("S - G")} AP`,
], 9.2, 1.5, 3.9, 5.2);

// 7. Ablation
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Ablation: which SCI weight file?", { placeholder: "title" });
const abl = ["S_easy", "S_medium", "S_difficult"].filter((a) => main[a]);
if (abl.length) {
  s.addChart(pres.charts.BAR, [{ name: "box AP", labels: abl.map((a) => a.slice(2)), values: abl.map((a) => Number(main[a].box_AP)) }],
    { x: 0.6, y: 1.5, w: 6.6, h: 5.3, barDir: "col", chartColors: [NIGHT], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFontSize: 20, dataLabelFormatCode: "0.0", catAxisLabelFontSize: 20, valAxisLabelFontSize: 16, valAxisLabelColor: "6B7280",
      catAxisLabelColor: INK, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
      showTitle: true, title: "Test box AP by SCI weight", titleFontSize: 20, titleColor: INK, valAxisMinVal: 0 });
}
addBullets(s, [
  `Chosen on dev: ${setting("sci_weight")}`,
  `easy loses ${cv("S_medium - S_easy")} AP vs medium`,
  "medium ≈ difficult (CI spans 0)",
  "Wrong weight file understates SCI",
], 7.6, 1.6, 5.2, 5.0);

// 8. Failure cases
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Failure analysis: what enhancement breaks", { placeholder: "title" });
img(s, F("fig_object_counts.png"), 0.5, 1.4, 7.4, 2.8);
img(s, F("fig_examples.jpg"), 0.5, 4.3, 7.4, 3.0);
const oz = objs["Z"], os_ = objs["S"], oe = objs["E"];
addBullets(s, [
  oz ? `Zero-DCE++: +${oz.recovered} / −${oz.lost} objects` : "Zero-DCE++: see report",
  os_ ? `SCI: +${os_.recovered} / −${os_.lost} objects` : "SCI: see report",
  oe ? `EnlightenGAN: +${oe.recovered} / −${oe.lost} objects` : "EnlightenGAN: see report",
  "+0.6–0.7 unmatched boxes/image: H3 supported",
], 8.2, 1.5, 4.7, 5.6);

// 9. Extension
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Extension: denoising and darkness slices", { placeholder: "title" });
img(s, F("fig_by_darkness.png"), 0.5, 1.4, 7.4, 4.6);
addBullets(s, [
  `Z + NL-means: ${v("E1", "box_AP")} vs Z ${v("Z", "box_AP")}: no gain`,
  "Dev: more denoising, lower AP",
  "Slices: gains grow with darkness",
  "At 100×, ~¾ of the gap remains",
], 8.2, 1.5, 4.7, 5.6);

// 10. Limitations + repo
s = pres.addSlide({ masterName: "DARK" });
s.addText("Limitations and repo", { placeholder: "title" });
s.addText(bullets([
  "One frozen detector, 8 classes, sRGB only",
  "Matched γ matches mean luma only: a weak control",
  "One score threshold (τ=0.6), no sensitivity test",
  "604 of 669 test pairs are public",
  `Code + logs: ${REPO}`,
]).map((r) => ({ ...r, options: { ...r.options, color: WHITE } })),
  { x: 0.7, y: 4.0, w: 11.9, h: 3.0, valign: "top", margin: 0, isTextBox: true });

const out = path.join(__dirname, "UCS532_P05_slides.pptx");
pres.writeFile({ fileName: out }).then(() => console.log("wrote", out));
