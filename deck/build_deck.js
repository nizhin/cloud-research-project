// Builds lora_cache_results.pptx from the final run (final_20261208T034456Z).
// Numbers are copied from findings.md, runs.csv, regime_table.csv, pooled_sign_tests.csv, the Phase 4 SLO probe
// and aggregate/phase7_summary, phase8_rate_probe, phase11_slo_capacity, phase12_regime_signals, phase13_structured, phase14_warm_vs_cold.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const THEME = {
  name: "LoRA Cache",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E252B", lt1: "FFFFFF", dk2: "33424D", lt2: "EEF1F3",
    accent1: "E0A030", accent2: "2A9D8F", accent3: "8C99A3", accent4: "C8553D",
    accent5: "5B7083", accent6: "C9D3DA", hlink: "2A9D8F", folHlink: "5B7083",
  },
};
const HEX = THEME.colors;
const LRU = HEX.accent3, LEARN = HEX.accent2, ORACLE = HEX.accent1, WORSE = HEX.accent4;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "Predictive LoRA adapter caching vs LRU in vLLM";
pres.author = "Quenton Ni, Theo Nguyen, Sudeep Srisailapu, Tien Cao";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.8, fontSize: 44, bold: true,
        color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 2.2, fontSize: 18,
        color: C.accent6, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_LIST",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 1.0, fontSize: 36, bold: true,
        color: C.background1, fontFace: THEME.headFontFace, valign: "middle", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 1.9, w: 11.7, h: 4.9, fontSize: 20,
        color: C.background1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontSize: 28, bold: true,
        color: C.text1, fontFace: THEME.headFontFace, valign: "middle", align: "left" }, text: "" } },
    { text: { text: "CSCI 5144 · Predictive LoRA caching", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent5 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
});

let n = 0;
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function text(s, t, o) { s.addText(t, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 15, ...o }); }
function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { type: "none" }, objectName: name });
}
function dot(s, x, y, color, label) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { type: "none" } });
  s.addText(label, { isTextBox: true, x, y, w: 0.5, h: 0.5, align: "center", valign: "middle", fontSize: 14, bold: true,
    color: C.background1, margin: 0 });
}
const AX = () => ({
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt",
  valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" },
  titleColor: HEX.dk1, titleFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontSize: 11,
  valAxisTitleColor: HEX.dk2, valAxisTitleFontSize: 11, catAxisTitleColor: HEX.dk2, catAxisTitleFontSize: 11,
  legendColor: HEX.dk2, legendFontSize: 11,
});

// ---------- 1. title ----------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Introduction" });
s.addText("When does predictive LoRA caching beat LRU?", { placeholder: "title" });
s.addText([
  { text: "Prefetching LoRA adapters in vLLM 0.32 on one consumer GPU", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "CSCI 5144 Cloud Computing · Final project · December 2026", options: { breakLine: true, fontSize: 15 } },
  { text: "Quenton Ni · Theo Nguyen · Sudeep Srisailapu · Tien Cao", options: { fontSize: 15 } },
], { placeholder: "body" });
s.addNotes("Our question: in multi-LoRA serving, can predicting which adapter is needed next, and loading it early, beat a plain LRU cache? We ran 1,528 GPU replays to map where it can, whether history-based predictors get there, and which signals do.");

// ---------- 2. goal ----------
s = content("Goal: hide adapter load time behind prediction", "Introduction");
text(s, [
  { text: "The problem", options: { bold: true, fontSize: 18, breakLine: true, color: C.text2 } },
  { text: "A multi-LoRA server keeps only a few adapters in GPU slots. A request for any other adapter waits while its weights are copied from CPU memory, on the engine thread.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Research questions", options: { bold: true, fontSize: 18, breakLine: true, color: C.text2 } },
  { text: "RQ1  In which regimes is there headroom over LRU at all?", options: { bullet: false, breakLine: true } },
  { text: "RQ2  Do learned predictors (EWMA, Markov, LogReg) capture it?", options: { breakLine: true } },
  { text: "RQ3  How fast do policies recover after popularity drifts?", options: { breakLine: true } },
  { text: "RQ4  Does prediction raise capacity under a latency SLO?" },
], { x: 0.6, y: 1.5, w: 6.2, h: 5.2, paraSpaceAfter: 6 });
// diagram: library -> slots -> requests
card(s, 7.4, 1.6, 5.3, 4.9, "diagram");
const boxes = [
  { y: 1.95, label: "CPU adapter library", sub: "8 / 32 / 64 adapters", fill: HEX.accent6 },
  { y: 3.55, label: "GPU LoRA slots", sub: "25% of the library", fill: HEX.accent2 },
  { y: 5.15, label: "Requests", sub: "batched decode, ~30 ms/step", fill: HEX.accent5 },
];
for (const b of boxes) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.3, y: b.y, w: 3.5, h: 1.0, rectRadius: 0.08, fill: { color: b.fill }, line: { type: "none" } });
  s.addText([{ text: b.label, options: { bold: true, breakLine: true } }, { text: b.sub, options: { fontSize: 13 } }],
    { isTextBox: true, x: 8.3, y: b.y, w: 3.5, h: 1.0, align: "center", valign: "middle", fontSize: 16, margin: 0,
      color: b.fill === HEX.accent6 ? C.text1 : C.background1 });
}
for (const y of [2.95, 4.55]) {
  s.addShape(pres.shapes.LINE, { x: 10.05, y, w: 0, h: 0.6, line: { color: HEX.dk2, width: 2, endArrowType: "triangle" } });
}
text(s, "miss = synchronous load", { x: 10.25, y: 3.05, w: 2.3, h: 0.4, fontSize: 12, italic: true, color: C.accent4 });
text(s, "prefetch = load it before it's asked for", { x: 10.25, y: 4.65, w: 2.4, h: 0.5, fontSize: 12, italic: true, color: C.text2 });
s.addNotes("vLLM keeps max_loras adapters on the GPU. On a miss the adapter is loaded synchronously on the engine thread, so every request in the batch waits. A predictive policy tries to load the next adapter early, or keep the right ones resident.");

// ---------- 3. setup ----------
pres.addSection({ title: "Setup and method" });
s = content("Setup: one RTX 5060 Ti, three adapter sizes, ten workloads", "Setup and method");
const setup = [
  ["Hardware", "RTX 5060 Ti 16 GB (Blackwell, sm_120)\nWSL2 Ubuntu 26.04, 24 GB RAM\nPinned memory off (could not pin 9.5 GB)"],
  ["Serving stack", "vLLM 0.32, in-process engine\nQwen2.5-1.5B-Instruct, bf16\nEager mode (CUDA graphs as an ablation)"],
  ["Adapters", "S: rank 8, q/v, 2 MB\nM: rank 16, all 7 modules, 37 MB\nL: rank 64, all 7 modules, 148 MB"],
  ["Workloads", "6 synthetic scenarios + Azure Functions 2021\n3 structured: sessions, periodic, pipelines\n60 s replays, 3 seeds, 64/16 tokens"],
];
setup.forEach(([h, b], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.6 + Math.floor(i / 2) * 2.6;
  card(s, x, y, 5.95, 2.3, "setup-" + h);
  dot(s, x + 0.3, y + 0.3, [HEX.accent5, HEX.accent2, HEX.accent1, HEX.accent4][i], String(i + 1));
  text(s, h, { x: x + 1.0, y: y + 0.33, w: 4.7, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
  text(s, b, { x: x + 1.0, y: y + 0.95, w: 4.75, h: 1.3, fontSize: 16 });
});
s.addNotes("Everything ran locally in WSL2. Adapters are synthetic but shape-matched: the cache cost depends on tensor size, not on what the adapter learned. Library sizes 8, 32 and 64, with GPU slots set to 25% of the library.");

// ---------- 4. method ----------
s = content("Method: simulate first, spend GPU time where headroom is", "Setup and method");
const steps = [
  ["Calibrate", "Measure one miss per class, the decode step and the capacity knee"],
  ["Simulate", "Tune predictors on held-out seeds; pick GPU policies before any GPU result"],
  ["Regime map", "9 configs × 2 scenarios × 3 seeds, with an LRU A/A repeat for the noise floor"],
  ["Deep dive", "Target regime: 6 scenarios, drift, SLO capacity, factor sweeps, ablations"],
  ["Exploratory", "Phases 6 to 14, added after results: Azure, lookahead, load, structured traffic, warm cache"],
];
steps.forEach(([h, b], i) => {
  const x = 0.6 + i * 2.48;
  card(s, x, 1.6, 2.3, 2.9, "step-" + h);
  dot(s, x + 0.2, 1.8, i === 4 ? HEX.accent5 : HEX.accent2, String(i + 1));
  text(s, h, { x: x + 0.2, y: 2.45, w: 1.95, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  text(s, b, { x: x + 0.2, y: 2.95, w: 1.95, h: 1.5, fontSize: 13 });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 2.3, y: 3.05, w: 0.18, h: 0, line: { color: HEX.dk2, width: 1.5, endArrowType: "triangle" } });
});
text(s, "Policies compared on the GPU", { x: 0.6, y: 4.85, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
const pols = [
  ["LRU", "vLLM's default; the baseline", LRU],
  ["Freq-retain, EWMA+R1, EWMA+admission", "frequency / recency predictors with a cost-aware admission rule", LEARN],
  ["Markov+idle", "best learned policy in the simulator; prefetches only when the engine is idle", LEARN],
  ["Oracle+admission", "knows the future trace: the upper bound on what prediction can buy", ORACLE],
];
pols.forEach(([h, b, col], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 5.35 + Math.floor(i / 2) * 0.75;
  s.addShape(pres.shapes.OVAL, { x, y: y + 0.08, w: 0.22, h: 0.22, fill: { color: col }, line: { type: "none" } });
  text(s, [{ text: h + ": ", options: { bold: true } }, { text: b }], { x: x + 0.35, y, w: 5.7, h: 0.7, fontSize: 13 });
});
s.addNotes("Policies were chosen by the simulator before any GPU result, to avoid picking winners after the fact. Each comparison is paired: same trace, same seed, policy vs LRU. The LRU A/A repeat gives the noise floor; a difference counts only if it clears the decision rule. Phases 6 to 14 were added after we saw the results, so we report them as exploratory. For Phase 13 we fixed the generators, tuning and simulator predictions in a file before any GPU replay.");

// ---------- 5. miss cost ----------
pres.addSection({ title: "Results" });
s = content("A miss costs 4 ms for small adapters and 23 ms for large ones", "Results");
s.addChart(pres.charts.BAR, [{ name: "Load time per miss (ms)", labels: ["S (rank 8, 2 MB)", "M (rank 16, 37 MB)", "L (rank 64, 148 MB)"], values: [4.1, 11.0, 22.6] }], {
  x: 0.6, y: 1.5, w: 7.4, h: 5.2, barDir: "col", chartColors: [HEX.accent5, HEX.accent2, HEX.accent1], varyColors: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\" ms\"", showLegend: false,
  showTitle: true, title: "Synchronous load per miss (paired diagnostic, 95% CI ±1 ms)", valAxisMinVal: 0, valAxisMaxVal: 25,
  valAxisTitle: "ms", showValAxisTitle: true, ...AX(),
});
const stats = [["14%", "of a decode step (S)"], ["37%", "of a decode step (M)"], ["74%", "of a decode step (L)"]];
stats.forEach(([big, small], i) => {
  card(s, 8.5, 1.55 + i * 1.3, 4.2, 1.15, "stat-" + i);
  text(s, big, { x: 8.75, y: 1.62 + i * 1.3, w: 1.6, h: 1.0, fontSize: 36, bold: true, color: [C.accent5, C.accent2, C.accent1][i], valign: "middle" });
  text(s, small, { x: 10.4, y: 1.62 + i * 1.3, w: 2.2, h: 1.0, fontSize: 15, valign: "middle" });
});
text(s, "With CUDA graphs the decode step drops to 13 ms, so one L miss costs 174% of a step: the bigger the speedup elsewhere, the more a miss matters.",
  { x: 8.5, y: 5.6, w: 4.2, h: 1.1, fontSize: 13, italic: true, color: C.text2 });
s.addNotes("Load cost scales with adapter size and does not depend on the library size. Under WSL2 with pageable memory these are upper bounds; pinned copies were 1.76x faster in our test.");

// ---------- 6. regime map ----------
s = content("Headroom is mainly in large adapters: up to 10 ms per request", "Results");
const cfgs = ["S8x2", "S32x8", "S64x16", "M8x2", "M32x8", "M64x16", "L8x2", "L32x8", "L64x16"];
s.addChart(pres.charts.BAR, [
  { name: "Oracle+admission (upper bound)", labels: cfgs, values: [1.11, -0.12, 0.43, 2.82, 0.46, 2.17, 6.02, 9.75, 10.04] },
  { name: "EWMA+admission (learned)", labels: cfgs, values: [0.12, 0.01, -0.07, 0.15, 0.07, 0.03, 0.58, -0.32, -0.02] },
], {
  x: 0.6, y: 1.5, w: 8.6, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [ORACLE, LEARN],
  showValue: false, showLegend: true, legendPos: "b", showTitle: true,
  title: "Load-delay saved vs LRU (ms per request, Phase 2 regime map)", valAxisTitle: "ms/request saved", showValAxisTitle: true,
  catAxisTitle: "class · library size × GPU slots", showCatAxisTitle: true, ...AX(),
});
text(s, [
  { text: "Reading the map", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "A/A noise floor is 0.1 to 0.7 ms per request, so every L and most M configurations have real headroom.", options: { bullet: true, breakLine: true } },
  { text: "Small adapters: a miss is cheap and there is almost nothing to win.", options: { bullet: true, breakLine: true } },
  { text: "EWMA+admission captures roughly 0% of the headroom anywhere.", options: { bullet: true, breakLine: true } },
  { text: "Target regime chosen automatically: L64x16.", options: { bullet: true, bold: true } },
], { x: 9.5, y: 1.6, w: 3.3, h: 5.2, fontSize: 14, paraSpaceAfter: 8 });
s.addNotes("Each bar is the paired difference against LRU, averaged over two scenarios and three seeds. The oracle bars are the ceiling for any predictor. The learned bars sit at zero.");

// ---------- 7. target regime ----------
s = content("In the target regime, only the oracle beats LRU", "Results");
const p3 = ["LRU", "Freq-retain", "EWMA+R1", "EWMA+admission", "Markov+idle", "Oracle+admission"];
s.addChart(pres.charts.BAR, [{ name: "Load delay (ms/request)", labels: p3, values: [18.16, 18.10, 18.02, 18.19, 18.23, 8.12] }], {
  x: 0.6, y: 1.5, w: 8.2, h: 5.3, barDir: "bar", chartColors: [LRU, LEARN, LEARN, LEARN, LEARN, ORACLE], varyColors: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: false, showTitle: true,
  title: "Load delay per request, L64x16, 6 scenarios × 3 seeds (Phase 3)", valAxisMinVal: 0, valAxisMaxVal: 22,
  valAxisTitle: "ms per request", showValAxisTitle: true, catAxisOrientation: "maxMin", ...AX(),
});
const big3 = [["−10.4 ms", "median per request, Oracle vs LRU (18 of 18 cells better, p < 0.0001)", C.accent1],
  ["≈ 0 ms", "every other policy: all 24 scenario cells show no detectable difference", C.accent2]];
big3.forEach(([b, t, col], i) => {
  card(s, 9.1, 1.6 + i * 2.6, 3.6, 2.35, "callout-" + i);
  text(s, b, { x: 9.35, y: 1.75 + i * 2.6, w: 3.2, h: 0.85, fontSize: 36, bold: true, color: col });
  text(s, t, { x: 9.35, y: 2.6 + i * 2.6, w: 3.2, h: 1.3, fontSize: 14 });
});
s.addNotes("Oracle halves load delay and cuts mean TTFT by about 10 ms. The four learned or frequency policies are statistically indistinguishable from LRU. Drift recovery (RQ3) tells the same story: Oracle recovers within the first 5 s window, every other policy takes about 8 s, the same as LRU.");

// ---------- 8. why ----------
s = content("Why: the learned predictors almost never act", "Results");
s.addChart(pres.charts.BAR, [
  { name: "Demand loads (misses)", labels: p3, values: [46.76, 47.28, 45.79, 46.82, 46.88, 4.02] },
  { name: "Prefetch loads", labels: p3, values: [0, 0, 1.08, 0, 0, 42.65] },
], {
  x: 0.6, y: 1.5, w: 7.6, h: 5.3, barDir: "bar", barGrouping: "clustered", chartColors: [WORSE, ORACLE],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "b", showTitle: true,
  title: "Loads per 100 requests, L64x16 (Phase 3)", valAxisMinVal: 0, valAxisMaxVal: 55, catAxisOrientation: "maxMin", ...AX(),
});
text(s, [
  { text: "The rules block them", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Admission rejects nearly every candidate; the idle rule waits for an idle engine that never comes under load.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Without the rules, the predictor still declines", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Plain Markov and EWMA (no rule, Phase 6) prefetch only ~1 per 100 requests: an off-GPU adapter rarely outranks the 16 already resident.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Better calibration ≠ better caching", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Markov's log-loss beats EWMA (0.16 vs 0.25), but top-k precision is identical (0.08; oracle 0.15)." },
], { x: 8.5, y: 1.55, w: 4.3, h: 5.3, fontSize: 14 });
s.addNotes("The oracle replaces 43 of 47 misses per 100 requests with prefetches, none wasted. The learned policies leave misses unchanged. Phase 6 removed the rules to check whether the rules alone were to blame: they are not. Phase 9 ran the proposal's third predictor, logistic regression, on the same cells: 0 prefetches in 71 of 72 replays and no detectable difference from LRU in 18 of 18 cells.");

// ---------- 9. SLO ----------
s = content("Under a 2× TTFT SLO, only the oracle stays inside it", "Results");
const rates = ["1.0", "1.5", "2.0", "2.5", "3.0", "4.0"];
s.addChart(pres.charts.LINE, [
  { name: "LRU", labels: rates, values: [77.3, 84.2, 97.6, 81.0, 81.3, 84.5] },
  { name: "Markov+admission", labels: rates, values: [74.2, 83.2, 84.2, 81.3, 81.5, 85.1] },
  { name: "Oracle+admission", labels: rates, values: [56.5, 61.4, 61.4, 60.1, 60.8, 75.0] },
  { name: "SLO (2 × unloaded TTFT = 63 ms)", labels: rates, values: [63.1, 63.1, 63.1, 63.1, 63.1, 63.1] },
], {
  x: 0.6, y: 1.5, w: 8.2, h: 5.3, chartColors: [LRU, LEARN, ORACLE, HEX.dk1], lineSize: 2.5, lineDataSymbol: "circle",
  lineDataSymbolSize: 7, showLegend: true, legendPos: "b", showTitle: true, title: "p95 TTFT vs arrival rate, L64x16 (Phase 4)",
  valAxisMinVal: 40, valAxisMaxVal: 100, valAxisTitle: "p95 TTFT (ms)", showValAxisTitle: true,
  catAxisTitle: "arrival rate (req/s)", showCatAxisTitle: true, ...AX(),
});
text(s, [
  { text: "Capacity at the SLO", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Oracle: 3.2 req/s", options: { bullet: true, breakLine: true } },
  { text: "LRU and the learned policies: below 1 req/s; misses alone push p95 past 63 ms", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Looser SLOs are probe noise", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "At 2.5× and 3× the one-seed probe puts LRU below policies that barely prefetch. We do not read that as a policy effect.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Small adapters (S8x2): no policy changes capacity (all ≈ 1.0 req/s).", options: { italic: true } },
], { x: 9.1, y: 1.55, w: 3.7, h: 5.3, fontSize: 14 });
s.addNotes("The rate grid was set from a capacity knee of 2 req/s, but for class L the knee was triggered by miss latency, not by GPU saturation: p95 stays flat to 4 req/s. So capacity numbers for L are indicative, and the sensitivity table matters. At 3x the SLO, LRU reached 1.9 req/s while EWMA+R1 and Markov+admission reached 4 or more, although both barely prefetch: that is one-seed noise. Phase 11 repeats the probe with 3 seeds.");

// ---------- 10. exploratory azure ----------
s = content("Exploratory: on Azure traffic, learned prefetching wastes loads", "Results");
const az = ["Oracle+admission", "Freq-retain", "EWMA+admission", "EWMA+R1", "Markov+R1", "Markov", "Markov+idle"];
const azv = [-4.01, -0.08, -0.03, -0.01, 0.40, 0.51, 0.66];
s.addChart(pres.charts.BAR, [{ name: "Δ load delay vs LRU", labels: az, values: azv }], {
  x: 0.6, y: 1.5, w: 7.9, h: 5.3, barDir: "bar", chartColors: [ORACLE, LEARN, LEARN, LEARN, WORSE, WORSE, WORSE], varyColors: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", showLegend: false, showTitle: true,
  title: "Δ load delay vs LRU (ms/request; negative is better), Azure 2021 on L32x8", valAxisMinVal: -5, valAxisMaxVal: 1.5,
  catAxisOrientation: "maxMin", catAxisLabelPos: "low", ...AX(),
});
text(s, [
  { text: "Why L32x8", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "No 180 s window of the trace has 64 active functions, so Azure could not run on the 64-adapter target.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "What we saw", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Markov prefetches 4.8 per 100 requests, 2.2 of them wasted.", options: { bullet: true, breakLine: true } },
  { text: "None of the learned differences clears the noise floor (3 seeds).", options: { bullet: true, breakLine: true } },
  { text: "Oracle saves 4 ms per request on average but its p95 TTFT rises from 76 to 112 ms: synchronous prefetches stall the batch.", options: { bullet: true } },
], { x: 8.8, y: 1.55, w: 4.0, h: 5.3, fontSize: 14 });
s.addNotes("This block was added after the pre-registered phases, so it is exploratory. The oracle tail-latency result is the most interesting: because vLLM 0.32 loads adapters synchronously on the engine thread, even perfect prefetching can hurt the tail. That points straight at overlapped loading as the next step.");

// ---------- 11. exploratory: lookahead, cold vs warm ----------
pres.addSection({ title: "Exploratory: better signals" });
s = content("Knowing the next request 50 to 100 ms ahead saves 6 to 10 ms", "Exploratory: better signals");
const p7 = ["Look100+admission", "Look50+idle", "MarkovW+idle"];
s.addChart(pres.charts.BAR, [
  { name: "Empty cache at start (Phase 7)", labels: p7, values: [9.96, 6.04, 2.47] },
  { name: "Warm cache at start (Phase 14)", labels: p7, values: [9.66, 5.96, 1.45] },
], {
  x: 0.6, y: 1.5, w: 7.9, h: 5.3, barDir: "bar", barGrouping: "clustered", chartColors: [HEX.accent6, LEARN],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true,
  title: "Load delay saved vs LRU, L64x16, 7 scenarios × 3 seeds (ms per request)", valAxisMinVal: 0, valAxisMaxVal: 12,
  catAxisOrientation: "maxMin", ...AX(),
});
const c7 = [["21 / 21", "cells better for both lookahead policies, with either start", C.accent2],
  ["−21 ms", "p95 TTFT for Look100+admission with a warm cache; the oracle gets −20.9", C.accent1],
  ["−1.5 ms", "MarkovW with a warm cache: 40% of its gain came from the empty start", C.accent5]];
c7.forEach(([b, t, col], i) => {
  card(s, 8.8, 1.55 + i * 1.75, 3.9, 1.55, "callout7-" + i);
  text(s, b, { x: 9.05, y: 1.65 + i * 1.75, w: 3.5, h: 0.6, fontSize: 28, bold: true, color: col });
  text(s, t, { x: 9.05, y: 2.25 + i * 1.75, w: 3.5, h: 0.8, fontSize: 14 });
});
s.addNotes("Lookahead means the policy sees which adapter each request will use 50 or 100 ms before the request arrives, as a router or an agent framework could. MarkovW is a Markov predictor warm-started on a separate history trace. Phases 1 to 12 started every replay with an empty GPU cache; Phase 14 first loads LRU's state at the end of the history window. Lookahead's gain does not change; MarkovW's drops from 2.5 to 1.5 ms. The gain comes from loading at moments with fewer requests in flight, not from fewer loads.");

// ---------- 12. exploratory: load and capacity ----------
s = content("The gain shrinks as load rises and is within noise at 6 req/s", "Exploratory: better signals");
const rr = ["2", "3", "4", "6"];
s.addChart(pres.charts.LINE, [
  { name: "Look50+admission", labels: rr, values: [8.34, 5.68, 5.21, 2.84] },
  { name: "Look100+admission", labels: rr, values: [7.94, 5.99, 5.55, 2.44] },
  { name: "MarkovW+idle", labels: rr, values: [2.32, 1.38, 3.16, 2.94] },
], {
  x: 0.6, y: 1.5, w: 7.9, h: 5.3, chartColors: [LEARN, ORACLE, LRU], lineSize: 2.5, lineDataSymbol: "circle",
  lineDataSymbolSize: 7, showLegend: true, legendPos: "b", showTitle: true,
  title: "Load delay saved vs LRU, L64x16, 2 scenarios × 3 seeds (Phases 8 and 10)", valAxisMinVal: 0, valAxisMaxVal: 10,
  valAxisTitle: "ms per request saved", showValAxisTitle: true, catAxisTitle: "arrival rate (req/s)", showCatAxisTitle: true, ...AX(),
});
text(s, [
  { text: "Error bars matter", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Look50+admission: 8.3 ± 1.4 ms at 2 req/s, 2.8 ± 3.8 at 6 req/s.", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Capacity at 2.5× unloaded TTFT", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Per seed, req/s (Phase 11):", options: { breakLine: true } },
  { text: "LRU: 1.7, below 1, below 1", options: { bullet: true, breakLine: true } },
  { text: "Look50+admission: 1.7, 5.0, 4.1", options: { bullet: true, breakLine: true } },
  { text: "Oracle: 4.3, 6.5, 4.8", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "At 2× only the oracle has a capacity.", options: { italic: true } },
], { x: 8.8, y: 1.55, w: 3.9, h: 5.3, fontSize: 14 });
s.addNotes("At higher rates the batch is rarely small, so there are fewer quiet moments to move a load into. MarkovW here started from an empty cache, so its line overstates it slightly (see the previous slide). The SLO capacity spread across seeds is large, so treat Phase 11 as direction, not size.");

// ---------- 13. exploratory: regime ----------
s = content("Lookahead gains follow the miss cost, and can beat the oracle", "Exploratory: better signals");
s.addChart(pres.charts.BAR, [
  { name: "Look100+admission (Phases 7 and 12)", labels: cfgs, values: [1.5, -0.1, 0.3, 4.6, 2.6, 1.6, 9.2, 10.2, 10.0] },
  { name: "Oracle+admission (Phase 2)", labels: cfgs, values: [1.11, -0.12, 0.43, 2.82, 0.46, 2.17, 6.02, 9.75, 10.04] },
], {
  x: 0.6, y: 1.5, w: 8.6, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [LEARN, ORACLE],
  showValue: false, showLegend: true, legendPos: "b", showTitle: true,
  title: "Load delay saved vs LRU (ms per request, 2 scenarios × 3 seeds)", valAxisTitle: "ms/request saved", showValAxisTitle: true,
  catAxisTitle: "class · library size × GPU slots", showCatAxisTitle: true, ...AX(),
});
text(s, [
  { text: "Reading the map", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Class L: 9 to 10 ms saved, 6 of 6 cells better in each configuration.", options: { bullet: true, breakLine: true } },
  { text: "Class M: 1.6 to 4.6 ms. Class S: 1.5 ms or less.", options: { bullet: true, breakLine: true } },
  { text: "On M8x2, M32x8 and L8x2 lookahead beats the oracle.", options: { bullet: true, bold: true } },
], { x: 9.5, y: 1.6, w: 3.3, h: 5.2, fontSize: 14, paraSpaceAfter: 8 });
s.addNotes("The oracle knows the whole future but still loads synchronously when a request needs it, under the admission rule. Lookahead loads during quieter steps. So the oracle's headroom is the bound for an equally timed policy, not for every policy. Same comparison as the regime map on slide 6.");

// ---------- 14. exploratory: structured workloads ----------
s = content("Structured traffic lets history beat LRU, but sessions do not", "Exploratory: better signals");
const p13 = ["Oracle+admission", "Look50+admission", "Gap+idle", "Succ+idle", "MarkovW+idle", "Pop+idle", "LogRegG+idle"];
s.addChart(pres.charts.BAR, [
  { name: "Chat sessions", labels: p13, values: [-5.9, -6.3, 2.3, 0.7, 0.2, 0.5, -0.3] },
  { name: "Periodic tenants", labels: p13, values: [-11.3, -10.7, -8.9, -7.9, -6.1, -5.2, -0.5] },
  { name: "Agent pipelines", labels: p13, values: [-9.6, -10.6, 3.7, -4.9, -2.2, -2.8, -0.3] },
], {
  x: 0.6, y: 1.5, w: 7.9, h: 5.3, barDir: "bar", barGrouping: "clustered", chartColors: [HEX.accent5, LEARN, ORACLE],
  showValue: false, showLegend: true, legendPos: "b", showTitle: true,
  title: "Change vs LRU, L64x16, warm cache, 3 seeds (ms/request; lower is better)",
  valAxisMinVal: -12, valAxisMaxVal: 5, catAxisOrientation: "maxMin", catAxisLabelPos: "low", ...AX(),
});
const c13 = [["−8.9 ms", "Gap+idle on periodic tenants: per-adapter gap timing, 3 of 3 seeds; popularity alone gives 5.2", C.accent2],
  ["−4.9 ms", "Succ+idle on agent pipelines: which adapter follows which; popularity alone gives 2.8", C.accent1],
  ["≈ 0", "every history policy on chat sessions, and on 37 MB adapters", C.accent5]];
c13.forEach(([b, t, col], i) => {
  card(s, 8.8, 1.55 + i * 1.75, 3.9, 1.55, "callout13-" + i);
  text(s, b, { x: 9.05, y: 1.65 + i * 1.75, w: 3.5, h: 0.6, fontSize: 28, bold: true, color: col });
  text(s, t, { x: 9.05, y: 2.25 + i * 1.75, w: 3.5, h: 0.8, fontSize: 14 });
});
s.addNotes("Three generators: chat sessions (bursts of turns per user), periodic tenants (each calls its adapter every 10 to 30 s), and agent pipelines (a fixed chain of adapters per job). Gap predicts from each adapter's inter-arrival histogram, Succ from which adapter follows which within 2 s, LogRegG adds both as features to logistic regression. Generators, tuning and the simulator's predictions were fixed before any GPU replay; the GPU matched them with r = 0.98 over 91 cells. LogRegG almost never prefetches, like LogReg. Also run on L32x8 (same pattern, wider spread) and M64x16 (only the oracle helps).");

// ---------- 15. trust ----------
pres.addSection({ title: "Conclusions" });
s = content("How much to trust these numbers", "Conclusions");
const trust = [["1,528", "GPU replays across Phases 2 to 14, none failed"], ["75 / 75", "validity checks passed"],
  ["r = 0.98", "simulator vs GPU load delay over all 1,528 replays"], ["54 / 54", "pre-registered effects of 2 ms or more kept their sign on the GPU"]];
trust.forEach(([b, t], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.6 + Math.floor(i / 2) * 2.0;
  card(s, x, y, 5.95, 1.75, "trust-" + i);
  text(s, b, { x: x + 0.35, y: y + 0.2, w: 2.9, h: 1.35, fontSize: 40, bold: true, color: C.accent2, valign: "middle" });
  text(s, t, { x: x + 3.3, y: y + 0.2, w: 2.45, h: 1.35, fontSize: 15, valign: "middle" });
});
text(s, [
  { text: "Limitations: ", options: { bold: true } },
  { text: "A/A noise floor 0.1 to 0.7 ms per request. Phases 1 to 12 started each replay with an empty GPU cache (Phase 14 reruns Phase 7 warm); synthetic shape-matched adapters; fixed 64/16-token requests; one consumer GPU under WSL2 with pageable memory (load costs are an upper bound); async scheduling off; Azure functions stand in for adapters, time-compressed; sign tests treat cells as independent." },
], { x: 0.6, y: 5.75, w: 12.1, h: 1.1, fontSize: 13, color: C.text2 });
s.addNotes("The run survived a vLLM GPU-memory leak and a FlashInfer build failure; both were worked around and the affected replays rerun. The simulator matches the GPU on demand loads with r = 1.00, which is why we trust it for screening. For the structured workloads its predictions were written down before the GPU run: r = 0.98 over 91 policy cells, mean error 0.7 ms.");

// ---------- 16. conclusions ----------
s = pres.addSlide({ masterName: "DARK_LIST", sectionTitle: "Conclusions" });
s.addText("Conclusions", { placeholder: "title" });
s.addText([
  { text: "Prediction pays off only when a miss is expensive: large adapters leave 6 to 10 ms per request on the table.", options: { bullet: true, breakLine: true } },
  { text: "Adapter-history predictors (EWMA, Markov, LogReg) tie LRU on the proposal's workloads: an off-GPU adapter rarely outranks the resident ones.", options: { bullet: true, breakLine: true } },
  { text: "History beats LRU when traffic has structure: 8.9 ms per request on periodic tenants, 4.9 on agent pipelines, nothing on chat sessions.", options: { bullet: true, breakLine: true } },
  { text: "50 to 100 ms of request lookahead saves 6 to 10 ms per request on large adapters, close to the oracle, up to 4 req/s.", options: { bullet: true, breakLine: true } },
  { text: "With synchronous loading, even perfect prefetches can hurt tail latency on bursty real traffic.", options: { bullet: true } },
], { placeholder: "body", fontSize: 18, paraSpaceAfter: 12 });
s.addNotes("RQ1: headroom exists for class L, a little for M, none for S. RQ2: not on the proposal's workloads; yes, partly, on structured traffic (exploratory, Phase 13). RQ3: oracle recovers within one window; learned policies are no faster than LRU. RQ4: at 2x the unloaded TTFT only the oracle has a capacity; at 2.5x lookahead raises it on 2 of 3 seeds (Phase 11). Phases 6 to 14 are exploratory.");

// ---------- 17. next steps ----------
s = content("Next steps", "Conclusions");
const next = [
  ["Overlap the load", "Prefetch on a separate CUDA stream so a load never stalls the batch; this is what made the oracle's tail worse."],
  ["Measure real lookahead", "We assumed a router or agent framework knows the adapter 50 to 100 ms ahead. Measure that on a real one."],
  ["Fix the capacity probe", "Set class-L probe rates from GPU saturation, not from a knee that misses already trigger."],
  ["Wider validation", "Pinned memory on native Linux, trained adapters, variable prompt lengths, more seeds for Azure."],
];
next.forEach(([h, b], i) => {
  const y = 1.55 + i * 1.3;
  card(s, 0.6, y, 12.1, 1.1, "next-" + i);
  dot(s, 0.85, y + 0.3, i === 0 ? HEX.accent1 : HEX.accent2, String(i + 1));
  text(s, h, { x: 1.6, y: y + 0.12, w: 3.4, h: 0.85, fontSize: 18, bold: true, color: C.text2, valign: "middle" });
  text(s, b, { x: 5.0, y: y + 0.12, w: 7.5, h: 0.85, fontSize: 15, valign: "middle" });
});
s.addNotes("The first item is the most promising: the cache decisions were never the bottleneck for the oracle; the synchronous load was.");

(async () => {
  const out = process.argv[2] || require("path").join(__dirname, "lora_cache_results.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
