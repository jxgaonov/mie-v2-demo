import fs from "fs";
import vm from "vm";
import path from "path";
import { fileURLToPath } from "url";

const here = path.dirname(fileURLToPath(import.meta.url));
const appPath = path.join(here, "..", "mie", "static", "app.js");

const task = {
  task_id: "T-panel",
  task_status: "DONE",
  verification_status: "REVIEW",
  order_verification: { material: { status: "REVIEW" }, batch: { status: "SKIPPED" } },
  images: [{ image_index: 0, raw_image_id: "IMG-1", "label-type": "supplier", processing_status: "PARTIAL", width: 240, height: 180 }],
  supplier_label: [{
    raw_image_id: "IMG-1",
    label_id: "L-001",
    label_info: [{ key: "material_name", value: "佛手", confidence: 0.9, source: "Qwen2.5-VL", text_regions: [] }],
    missing_fields: ["batch_no", "production_date", "expiry_date", "net_weight", "supplier"],
  }],
  tpx_label: [],
  process_info: { total_time_ms: 12, timing_mode: "run_all_wall_clock", stages: [] },
};

const stage = {
  stage_id: "FINALIZE",
  status: "COMPLETED",
  outputs: { revision: 1, response: task },
  dispatches: [{ state: "DONE" }],
  inputs: ["ocr-doc"],
  prerequisites: ["VERIFY"],
};

function makeEl(id) {
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: id === "business" ? "receiving_verification" : "",
    checked: true,
    disabled: false,
    className: "",
    dataset: {},
    style: {},
    width: 960,
    height: 640,
    classList: { toggle() {}, add() {}, remove() {} },
    addEventListener() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
    closest() { return null; },
    getContext() { return { clearRect() {}, fillRect() {}, fillText() {}, strokeRect() {} }; },
  };
}

const els = new Map();
const document = {
  getElementById(id) {
    if (!els.has(id)) els.set(id, makeEl(id));
    return els.get(id);
  },
  querySelectorAll() { return []; },
  querySelector() { return null; },
};
const context = {
  document,
  fetch: () => Promise.reject(new Error("offline")),
  setInterval: () => 0,
  console,
};
context.window = context;
context.globalThis = context;
vm.createContext(context);
vm.runInContext(
  fs.readFileSync(appPath, "utf8") + "\nglobalThis.__state = state;\nglobalThis.__renderSummary = renderSummary;\nglobalThis.__focusStage = focusStage;\n",
  context,
);

const state = context.__state;
state.taskId = task.task_id;
state.stage = "FINALIZE";
state.task = task;
state.stages = [stage];
state.snapshot = { task_status: "DONE" };
context.__renderSummary();

const summary = els.get("summary").innerHTML;
const section = (summary.split("已识别字段")[1] || "").split("<h2")[0];
const rows = [...section.matchAll(/<span class="fk">([^<]*)<\/span>\s*<span class="fv">([^<]*)<\/span>/g)].map((item) => [item[1], item[2]]);
const raw = JSON.parse(els.get("json").textContent);
const names = ["物料名称", "批次号", "生产日期", "有效期至", "净重", "供应商"];
const problems = [];
if (rows.map((item) => item[0]).join() !== names.join()) problems.push(`field rows ${JSON.stringify(rows)}`);
if (rows[0][1] !== "佛手") problems.push("recognized value missing");
if (rows.slice(1).some((item) => item[1] !== "未找到")) problems.push("gaps not visible");
if (raw.stage || raw.task) problems.push(`raw wrapper ${Object.keys(raw).join(",")}`);
if (raw.task_id !== "T-panel") problems.push("raw is not the business result");
if (JSON.stringify(raw).split("T-panel").length !== 2) problems.push("business result repeated");
if (JSON.stringify(raw).includes("dispatches")) problems.push("stage dispatch leaked into raw");
const before = els.get("json").textContent;
state.stages = [
  { stage_id: "DETECT", status: "COMPLETED", outputs: { images: [{ candidates: [{ candidate_id: "C-DETECT" }] }] }, dispatches: [{ state: "DONE" }] },
  { stage_id: "OCR", status: "COMPLETED", outputs: { documents: [{ text: "OCR-ONLY" }] }, dispatches: [{ state: "DONE" }] },
  stage,
];
context.__focusStage("DETECT");
const detectRaw = els.get("json").textContent;
context.__focusStage("OCR");
const ocrRaw = els.get("json").textContent;
if (detectRaw !== before || ocrRaw !== before) problems.push("selecting a node replaced the business result");
if (detectRaw.includes("C-DETECT") || ocrRaw.includes("OCR-ONLY") || detectRaw.includes("dispatches")) problems.push("node payload leaked into raw");
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log("six fields visible; raw business result stays one shape");
