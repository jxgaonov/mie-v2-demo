const STAGES = [
  ["RECEIVE", "收图"],
  ["QUALITY", "图片质量"],
  ["DETECT", "标签检测"],
  ["CROP", "标签裁剪"],
  ["OCR", "OCR 识别"],
  ["EXTRACT", "字段抽取"],
  ["PARSEQ", "批次重读"],
  ["FIELD_VLM", "字段补读"],
  ["STK_CODES", "STK 读码"],
  ["PPR_CODES", "PPR 读码"],
  ["VERIFY", "订单核验"],
  ["FINALIZE", "结果合并"],
];

const STAGE_ENGINES = {
  OCR: ["ocr"],
  EXTRACT: ["ocr"],
  PARSEQ: ["ocr"],
  FIELD_VLM: ["ocr", "vlm"],
};

const ENGINE_LABEL = { ocr: "OCR", vlm: "VLM" };

const STATUS = {
  READY: ["待执行", ""],
  RUNNING: ["执行中", "warn"],
  COMPLETED: ["已完成", "ok"],
  SKIPPED: ["已跳过", ""],
  BLOCKED: ["未就绪", ""],
  STALE: ["需重跑", "warn"],
  FAILED: ["失败", "err"],
  PROCESSING: ["处理中", "warn"],
  DONE: ["已完成", "ok"],
};

const VERIFY = {
  MATCH: ["一致", "ok"],
  MISMATCH: ["不一致", "err"],
  REVIEW: ["待复核", "warn"],
  CONFLICT: ["证据冲突", "warn"],
  NOT_FOUND: ["未找到", "warn"],
  AMBIGUOUS: ["待确认", "warn"],
  RECOGNIZED: ["已识别", ""],
  SKIPPED: ["已跳过", ""],
  NOT_REQUESTED: ["未核验", ""],
};

const BUSINESS = {
  material_preparation_verification: "备料核验",
  receiving_verification: "收料核验",
};

let viewEpoch = 0;

const state = {
  caller: "demo-pda",
  taskId: null,
  files: [],
  stage: "RECEIVE",
  snapshot: null,
  stages: [],
  task: null,
  imageIndex: 0,
  labelId: null,
  view: "raw",
  tab: "summary",
};

const $ = (id) => document.getElementById(id);
const titleOf = (id) => (STAGES.find(([key]) => key === id) || [id, id])[1];
const statusOf = (code) => STATUS[code] || [code || "-", ""];

function fmtMs(ms) {
  if (ms == null) return "";
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
  const m = Math.floor(ms / 60000);
  const s = Math.round((ms % 60000) / 1000);
  return `${m}m${String(s).padStart(2, "0")}s`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "X-Caller-Id": state.caller,
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    },
  });
  const text = await response.text();
  const body = text ? JSON.parse(text) : null;
  if (!response.ok) {
    const message = body?.error?.message || response.statusText;
    throw new Error(message);
  }
  return body;
}

function flash(message, isError = false) {
  const el = $("caption");
  el.textContent = message || "";
  el.classList.toggle("err", Boolean(isError));
}

function renderRail() {
  const locked = Boolean(state.snapshot?.active_run);
  const runnable = new Set(["READY", "STALE", "FAILED", "COMPLETED", "SKIPPED"]);
  const rerun = new Set(["COMPLETED", "SKIPPED", "FAILED", "STALE"]);

  $("stages").innerHTML = STAGES.map(([id, title], index) => {
    const row = state.stages.find((item) => item.stage_id === id);
    const status = row?.status || "BLOCKED";
    const [label, tone] = state.taskId ? statusOf(status) : ["", ""];
    const enabled = Boolean(state.taskId) && !locked && id !== "RECEIVE" && runnable.has(status);
    const action = rerun.has(status) ? "重跑" : "执行";
    const badges = (STAGE_ENGINES[id] || [])
      .map((engine) => `<i class="eng ${engine}">${ENGINE_LABEL[engine]}</i>`)
      .join("");
    return `<li class="row${state.stage === id ? " active" : ""}" data-stage="${id}">
      <span class="idx">${index + 1}</span>
      <span class="name"><span class="nt">${title}</span>${badges}</span>
      <span class="st ${tone}">${label}</span>
      <span class="ms">${fmtMs(row?.execution_ms)}</span>
      ${enabled ? `<button type="button" class="run" data-run="${id}">${action}</button>` : ""}
    </li>`;
  }).join("");

  const done = state.stages.filter((item) => ["COMPLETED", "SKIPPED"].includes(item.status)).length;
  const busy = locked || state.stages.some((item) => item.status === "RUNNING");
  $("progress").textContent = `${done} / ${STAGES.length}`;
  $("run-all").disabled = !state.taskId || locked;
  $("clear-run").disabled = !state.taskId || busy;
  renderTotal();
}

// 只有全流程执行才有墙钟总耗时；分步手动执行后端给的是各步求和，不展示
function renderTotal() {
  const info = state.task?.process_info;
  const ms = info?.timing_mode === "run_all_wall_clock" ? Number(info.total_time_ms) || 0 : 0;
  $("rail-total").classList.toggle("hidden", !ms);
  $("rail-total-value").textContent = ms ? fmtMs(ms) : "";
}

const ROLE = {
  supplier: "供应商标签",
  tpx: "贴纸标签",
  stk: "STK 码",
  ppr: "PPR 码",
};

function cropOutput() {
  return state.stages.find((item) => item.stage_id === "CROP")?.outputs || {};
}

function sameImage(item) {
  const image = state.task?.images?.[state.imageIndex];
  if (!image?.raw_image_id) return true;
  return item.raw_image_id === image.raw_image_id;
}

function cropLabels() {
  return (cropOutput().labels || []).filter(sameImage);
}

function cropCards() {
  const pending = (cropOutput().unassigned || []).filter((item) => item.raw_image_id && sameImage(item));
  return [...cropLabels(), ...pending];
}

function cardKey(item) {
  return item.label_id || item.candidate_id || "";
}

function cropCaption(item) {
  const retry = item.code_attempts?.retry;
  const modern = item.geometry_reason != null || item.code_attempts != null || item.edge_support != null;
  const evidence = item.role_evidence || [];
  const formatMismatch = item.role_status === "FORMAT_MISMATCH" || (
    evidence.includes("PROTOCOL_FORMAT_MISMATCH")
    && !evidence.includes("CODE_ROLE_CONFLICT")
    && !evidence.includes("HINT_PROTOCOL_CONFLICT")
  );
  if (formatMismatch) return "已扫码并归属，码格式不符合配置";
  const uncertain = item.role_status === "UNCERTAIN" || (!item.label_id && item.role_status && !["CONFIRMED", "UNCONFIRMED_RETRY"].includes(item.role_status));
  if (uncertain) {
    let text = evidence.includes("CODE_ROLE_CONFLICT") || evidence.includes("HINT_PROTOCOL_CONFLICT")
      ? "角色未确认 · 类别与有效码冲突"
      : "角色未确认 · 未找到可归属的有效码";
    if (retry?.executed) text += " · 已补读";
    else if (retry?.reason === "BUDGET") text += " · 补读因时间预算跳过";
    return text;
  }
  if (item.role_status === "UNCONFIRMED_RETRY") {
    let text = "有码类提示，尚无有效码";
    if (retry?.executed) text += " · 已补读";
    else if (retry?.reason === "BUDGET") text += " · 补读因时间预算跳过";
    return text;
  }
  if (item.crop_status && item.crop_status !== "READY") {
    const why = item.crop_reason || item.geometry_reason || "";
    const text = {
      WINDOW_EMPTY: "窗口为空",
      NO_SAFE_REGION: "有效区域不足",
      MAPPING_ERROR: "坐标映射无效",
      NO_CONTOUR: "没有找到外轮廓",
      LOW_EDGE_SUPPORT: "边缘支撑不足",
      QUAD_REJECTED: "轮廓未通过几何检查",
    }[why] || why;
    return text ? `无法生成标签图 · ${text}` : "无法生成标签图";
  }
  if (item.geometry_reason && item.geometry_source === "SAFE_RECT" && item.crop_status === "READY") {
    return "检测框裁剪，可继续识别";
  }
  if (!modern && item.geometry_source === "SAFE_RECT") return "回退";
  return "";
}

function currentLabel() {
  const labels = cropLabels();
  return labels.find((item) => item.label_id === state.labelId) || labels[0] || null;
}

function renderLabels() {
  const cards = cropCards();
  const labels = cropLabels();
  const canCrop = labels.some((item) => item.roi_ref);
  if (!canCrop) state.view = "raw";
  else if (!cards.some((item) => cardKey(item) === state.labelId)) state.labelId = labels[0]?.label_id || null;

  $("views").querySelectorAll(".view").forEach((button) => {
    button.disabled = button.dataset.view === "crop" && !canCrop;
    button.classList.toggle("on", button.dataset.view === state.view);
  });

  $("labels").innerHTML = cards
    .map((label) => {
      const key = cardKey(label);
      const size = label.roi_size_px ? `${label.roi_size_px[0]}×${label.roi_size_px[1]}` : "未生成";
      const caption = cropCaption(label);
      const on = key === state.labelId;
      const role = ROLE[label.role] || ROLE[label.role_hint] || label.role || label.role_hint || "未定";
      const id = label.label_id || label.candidate_id || "候选";
      return `<button type="button" class="lbl ${label.role || ""}${on ? " on" : ""}" data-label="${esc(key)}">
        <i></i><span>${esc(id)} · ${esc(role)} · ${esc(size)}${caption ? `<span class="warn"> · ${esc(caption)}</span>` : ""}</span>
      </button>`;
    })
    .join("");
}

function draw() {
  const canvas = $("view");
  const image = state.task?.images?.[state.imageIndex];
  $("empty").classList.toggle("hidden", Boolean(image));
  canvas.classList.toggle("hidden", !image);
  if (!image) return;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const stage = state.stages.find((item) => item.stage_id === state.stage);
  const payload = stage?.outputs || {};

  if (state.view === "crop") {
    drawCrop(ctx, canvas);
    return;
  }

  const ref = image.normalized_ref;
  const bitmap = ref ? state.blobs?.[ref] : null;
  if (!bitmap) {
    ctx.fillStyle = "#eef0f2";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#98a1ab";
    ctx.font = "14px Segoe UI";
    ctx.fillText(`${image.raw_image_id || "原图"}  ${image.width || "?"}×${image.height || "?"}`, 24, 40);
    ctx.strokeStyle = "#cfd5dc";
    ctx.strokeRect(0.5, 0.5, canvas.width - 1, canvas.height - 1);
    paintPolys(ctx, payload, image);
    return;
  }

  const scale = Math.min(canvas.width / bitmap.width, canvas.height / bitmap.height);
  const w = bitmap.width * scale;
  const h = bitmap.height * scale;
  ctx.fillStyle = "#eef0f2";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  paintPolys(ctx, payload, image, scale);
}

function drawCrop(ctx, canvas) {
  const label = currentLabel();
  ctx.fillStyle = "#eef0f2";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const hint = (text) => {
    ctx.fillStyle = "#98a1ab";
    ctx.font = "14px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(text, canvas.width / 2, canvas.height / 2);
    ctx.textAlign = "start";
  };
  if (!label) return hint("本图没有裁剪结果");
  if (!label.roi_ref) return hint(cropCaption(label) || `${label.label_id || label.candidate_id} 没有生成裁剪图`);
  const bitmap = state.blobs?.[label.roi_ref];
  if (!bitmap) return hint("裁剪图加载中…");

  const scale = Math.min(canvas.width / bitmap.width, canvas.height / bitmap.height);
  const w = bitmap.width * scale;
  const h = bitmap.height * scale;
  ctx.drawImage(bitmap, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  ctx.strokeStyle = "#c9d0d8";
  ctx.lineWidth = 1;
  ctx.strokeRect((canvas.width - w) / 2 + 0.5, (canvas.height - h) / 2 + 0.5, w - 1, h - 1);
}

function paintPolys(ctx, payload, image, scale = 1) {
  const polys = [];
  const push = (poly, color, text) => poly && polys.push({ poly, color, text });
  (payload.images || []).forEach((item) => {
    if (item.raw_image_id && image && item.raw_image_id !== image.raw_image_id) return;
    (item.candidates || []).forEach((cand) => push(cand.polygon_raw, "#c07a12", cand.class_id == null ? "" : `${cand.class_id}:${cand.class_name || cand.role_hint || ""} ${Number(cand.score || 0).toFixed(2)}`));
  });
  (payload.labels || []).forEach((label) => {
    if (label.raw_image_id && image && label.raw_image_id !== image.raw_image_id) return;
    push(label.polygon_raw, label.role === "supplier" ? "#1f7a4d" : "#1f5fa8", cropCaption(label));
  });
  (payload.unassigned || []).forEach((label) => {
    if (!label.raw_image_id || (image && label.raw_image_id !== image.raw_image_id)) return;
    push(label.polygon_raw, "#9a6408", cropCaption(label));
  });
  ctx.lineWidth = 2;
  ctx.font = "12px Segoe UI";
  polys.forEach(({ poly, color, text }) => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    poly.forEach((point, index) => {
      const x = point[0] * scale;
      const y = point[1] * scale;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
    if (text) {
      ctx.fillStyle = color;
      ctx.fillText(text, poly[0][0] * scale, Math.max(12, poly[0][1] * scale - 4));
    }
  });
}

const FIELD_LABEL = {
  material_name: "物料名称",
  batch_no: "批次号",
  production_date: "生产日期",
  expiry_date: "有效期至",
  net_weight: "净重",
  supplier: "供应商",
};

const OBSERVATION_LABEL = {
  shelf_life: "保质期",
  weighing: "称重",
  manufacturer: "生产商",
  origin: "产地",
};

const DECISION_LABEL = { ACCEPTED: "采纳", REJECTED: "拒绝", CONFLICT: "冲突" };

const esc = (text) =>
  String(text).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));

function decisionLines(field) {
  const decisions = field.decisions || [];
  const notable = decisions.some((item) => item.acceptance && item.acceptance !== "ACCEPTED");
  if (!notable) return "";
  return decisions
    .map((item) => {
      const label = DECISION_LABEL[item.acceptance] || item.acceptance || "";
      const why = item.acceptance === "ACCEPTED" || !item.reason ? "" : ` · ${item.reason}`;
      return `<li class="fwarn">${esc(item.value_raw || "—")} · ${esc(label + why)}</li>`;
    })
    .join("");
}

function fieldBlocks() {
  const groups = (state.task?.supplier_label || []).filter((entry) => (entry.label_info || []).length);
  if (!groups.length) return "";
  const all = groups.flatMap((entry) => entry.label_info);
  const read = all.filter((item) => item.value != null && item.value !== "").length;
  const multi = groups.length > 1;

  const list = (items) =>
    `<ul class="fields">${items
      .map((field) => {
        const has = field.value != null && field.value !== "";
        const conf = field.confidence != null ? `${Math.round(field.confidence * 100)}%` : "";
        return `<li class="fld${has ? "" : " miss"}">
          <span class="fk">${FIELD_LABEL[field.key] || field.key}</span>
          <span class="fv">${has ? esc(field.value) : "未识别"}</span>
          <span class="fc">${conf}</span>
        </li>${field.warning ? `<li class="fwarn">${esc(field.warning)}</li>` : ""}${decisionLines(field)}`;
      })
      .join("")}</ul>`;

  const body = multi
    ? groups.map((entry) => `<div class="fgroup">${esc(entry.label_id || "标签")}</div>${list(entry.label_info)}`).join("")
    : list(groups[0].label_info);

  const notes = groups.flatMap((entry) => entry.observations || []);
  const observed = notes.length
    ? `<ul class="fields observe">${notes
        .map(
          (item) => `<li class="fld">
          <span class="fk">${OBSERVATION_LABEL[item.key] || item.key}</span>
          <span class="fv">${esc(item.text || "")}</span>
          <span class="fc">观察</span>
        </li>`,
        )
        .join("")}</ul>`
    : "";

  return `<section class="sec"><h2>标签字段<span class="tally">${read} / ${all.length}</span></h2>${body}${observed ? `<h2 class="sub">可见观察</h2>${observed}` : ""}</section>`;
}

function summaryBlocks() {
  const stage = state.stages.find((item) => item.stage_id === state.stage);
  const task = state.task || {};
  const images = task.images || [];
  const taskStatus = state.taskId
    ? statusOf(task.task_status || state.snapshot?.task_status)
    : ["未收图", ""];
  const stageStatus = statusOf(stage?.status || "BLOCKED");
  const verify = task.verification_status ? VERIFY[task.verification_status] : null;
  const order = task.order_verification || {};
  const warnings = [...new Set((stage?.warnings || []).map((item) => item.message || item.code))];

  const rows = (pairs) => `<dl class="kv">${pairs.map(([k, v, tone]) => `<dt>${k}</dt><dd class="${tone || ""}">${v}</dd>`).join("")}</dl>`;

  const blocks = [];
  blocks.push(`<section class="sec"><h2>任务</h2>${rows([
    ["编号", state.taskId ? state.taskId.slice(0, 8) : "\u2014"],
    ["业务", BUSINESS[$("business").value] || "\u2014"],
    ["状态", taskStatus[0], taskStatus[1]],
    ["图片", images.length ? `${images.length} 张` : "\u2014"],
  ])}</section>`);

  blocks.push(`<section class="sec"><h2>当前环节</h2>${rows([
    ["环节", titleOf(state.stage)],
    ["状态", stageStatus[0], stageStatus[1]],
    ["耗时", stage?.execution_ms != null ? `${stage.execution_ms} ms` : "\u2014"],
    ["说明", stage?.reason || "\u2014"],
  ])}</section>`);

  const extra = [];
  if (order.order_id) extra.push(["订单", `${order.order_id} · ${order.order_line_id ?? "\u2014"}`]);
  const material = order.material;
  const batch = order.batch;
  if (material?.status) extra.push(["物料", `${(VERIFY[material.status] || [material.status])[0]}${material.observed ? ` · ${material.observed}` : ""}`, (VERIFY[material.status] || [])[1]]);
  if (batch?.status) extra.push(["批次", `${(VERIFY[batch.status] || [batch.status])[0]}${batch.observed ? ` · ${batch.observed}` : ""}`, (VERIFY[batch.status] || [])[1]]);
  blocks.push(`<section class="sec"><h2>核验结论</h2>${rows([
    ["结论", verify ? verify[0] : "未核验", verify ? verify[1] : ""],
    ...extra,
  ])}</section>`);

  const detected = detectRows();
  if (detected) blocks.push(detected);
  blocks.push(fieldBlocks());
  const checks = layoutRows();
  if (checks) blocks.push(checks);

  if (warnings.length) {
    blocks.push(`<section class="sec"><h2>提示</h2>${warnings.map((text) => `<div class="note">${text}</div>`).join("")}</section>`);
  }

  return blocks.join("");
}

function detectRows() {
  if (state.stage !== "DETECT") return "";
  const stage = state.stages.find((item) => item.stage_id === "DETECT");
  const payload = stage?.outputs || {};
  const model = payload.model || {};
  const rows = (payload.images || [])
    .filter(sameImage)
    .flatMap((item) => item.candidates || []);
  const verified = model.class_order_verified ? "已核对" : "未核对元数据";
  const head = [
    ["模型", model.model_id || "—"],
    ["类别", (model.classes || []).join(" / ") || "—"],
    ["顺序", verified],
  ];
  const body = rows
    .map((item) => `<li class="fld"><span class="fk">${esc(item.candidate_id || "")}</span><span class="fv">${item.class_id ?? "—"} · ${esc(item.class_name || item.role_hint || "")}</span><span class="fc">${Number(item.score || 0).toFixed(2)}</span></li>`)
    .join("");
  const table = `<dl class="kv">${head.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  return `<section class="sec"><h2>检测候选</h2>${table}${body ? `<ul class="fields">${body}</ul>` : ""}</section>`;
}

function layoutRows() {
  if (state.stage !== "EXTRACT") return "";
  const stage = state.stages.find((item) => item.stage_id === "EXTRACT");
  const labels = stage?.outputs?.labels || [];
  if (!labels.length) return "";
  const names = { A: "版式支持", B: "识别置信", C: "结构覆盖", D: "可见性", E: "读码要求" };
  const plain = (value) => {
    if (value == null || value === "") return "—";
    if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(3);
    if (typeof value === "string") return value;
    return JSON.stringify(value);
  };
  const rows = (pairs) => `<dl class="kv">${pairs.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  const body = labels
    .map((item) => {
      const route = item.route || {};
      const timings = route.timings_ms || {};
      const engine = (item.candidates || []).find((cand) => cand.engine)?.engine || route.executed_channel || "—";
      const checks = (route.checks || [])
        .map(
          (check) => `<li class="fld">
          <span class="fk">${check.check_id} ${names[check.check_id] || ""}</span>
          <span class="fv">${check.status} · 观测 ${esc(plain(check.observed))} · 门槛 ${esc(plain(check.expected))}</span>
          <span class="fc">${esc(check.reason || "")}</span>
        </li>`,
        )
        .join("");
      return `<h2 class="sub">${esc(item.label_id || "")}</h2>${rows([
        ["请求通道", route.requested_channel || "—"],
        ["实际通道", route.executed_channel || route.base_channel || "—"],
        ["引擎", engine],
        ["版式版本", route.layout_release_id || "—"],
        ["耗时", `排队 ${timings.layout_queue || 0} / 预处理 ${timings.layout_preprocess || 0} / 推理 ${timings.layout_inference || 0} / UIE ${timings.uie || 0} ms`],
      ])}<ul class="fields">${checks}</ul>`;
    })
    .join("");
  return `<section class="sec"><h2>版式检查</h2>${body}</section>`;
}

function renderSummary() {
  const task = state.task || {};
  const stage = state.stages.find((item) => item.stage_id === state.stage);
  $("summary").innerHTML = summaryBlocks();
  $("json").textContent = JSON.stringify({ task, stage }, null, 2);
  const [label] = statusOf(task.task_status || state.snapshot?.task_status);
  $("task-pill").textContent = state.taskId ? `${label} · ${state.taskId.slice(0, 8)}` : "未收图";
}

function imageMeta() {
  const meta = new Map();
  for (const row of state.stages) {
    for (const item of row.outputs?.images || []) {
      if (!item?.raw_image_id) continue;
      const current = meta.get(item.raw_image_id) || {};
      const size = item.metrics
        ? [item.metrics.width, item.metrics.height]
        : item.normalized_raw?.size || item.work_image?.size || [item.width, item.height];
      meta.set(item.raw_image_id, {
        width: current.width || size[0] || undefined,
        height: current.height || size[1] || undefined,
        normalized_ref:
          current.normalized_ref ||
          item.normalized_ref ||
          item.normalized_raw?.ref ||
          item.work_image?.ref,
      });
    }
  }
  return meta;
}

function clearLastRun() {
  if (!state.taskId || $("clear-run").disabled) return;
  viewEpoch += 1;
  for (const bitmap of Object.values(state.blobs || {})) {
    if (bitmap?.close) bitmap.close();
  }
  state.taskId = null;
  state.snapshot = null;
  state.stages = [];
  state.task = null;
  state.blobs = {};
  state.imageIndex = 0;
  state.labelId = null;
  state.view = "raw";
  state.stage = "RECEIVE";
  const canvas = $("view");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  renderRail();
  renderSummary();
  renderLabels();
  drawThumbs();
  draw();
  flash("已清空上次运行结果");
}

async function refresh() {
  const epoch = viewEpoch;
  const taskId = state.taskId;
  if (!taskId) {
    renderRail();
    return;
  }
  const snapshot = await api(`/v1/tasks/${taskId}/stages`);
  if (epoch !== viewEpoch || state.taskId !== taskId) return;
  const task = await api(`/v1/tasks/${taskId}`);
  if (epoch !== viewEpoch || state.taskId !== taskId) return;
  state.snapshot = snapshot;
  state.stages = snapshot.stages || [];
  state.task = task;
  const meta = imageMeta();
  if (state.task?.images) {
    state.task.images = state.task.images.map((image) => {
      const found = meta.get(image.raw_image_id) || {};
      return {
        ...image,
        width: image.width || found.width,
        height: image.height || found.height,
        normalized_ref: image.normalized_ref || found.normalized_ref,
      };
    });
  }
  await loadBlobs();
  renderRail();
  renderSummary();
  renderLabels();
  drawThumbs();
  draw();
}

async function loadBlobs() {
  state.blobs = state.blobs || {};
  const refs = [
    ...(state.task?.images || []).map((image) => image.normalized_ref),
    ...cropLabels().map((label) => label.roi_ref),
  ];
  for (const ref of refs) {
    if (!ref || state.blobs[ref]) continue;
    const response = await fetch(`/v1/assets/${ref}`, { headers: { "X-Caller-Id": state.caller } });
    if (!response.ok) continue;
    const blob = await response.blob();
    state.blobs[ref] = await createImageBitmap(blob);
  }
}

function drawThumbs() {
  const images = state.task?.images || [];
  $("thumbs").innerHTML = images.map((image, index) => {
    const dims = image.width && image.height ? ` · ${image.width}×${image.height}` : "";
    return `<button type="button" class="thumb${index === state.imageIndex ? " on" : ""}" data-image="${index}">图 ${index + 1}${dims}</button>`;
  }).join("");
}

async function receive() {
  if (!state.files.length) {
    flash("先选择图片", true);
    return;
  }
  const orderId = $("order-id").value.trim();
  const body = {
    image_base64: state.files.map((item) => item.base64),
    config: {
      business_type: $("business").value,
      enable_vlm_fallback: $("vlm").checked,
      qr_only: $("qr-only").checked,
    },
  };
  if (orderId) {
    body.order_context = { order_id: orderId, order_line_id: $("order-line").value.trim() || "10" };
  }
  const created = await api("/v1/tasks", { method: "POST", body: JSON.stringify(body) });
  state.taskId = created.task_id;
  state.stage = "RECEIVE";
  state.imageIndex = 0;
  state.labelId = null;
  state.view = "raw";
  flash(`已收图 ${created.images.length} 张`);
  await refresh();
}

async function runStage(stageId, rerun) {
  const row = state.stages.find((item) => item.stage_id === stageId);
  flash(`正在执行：${titleOf(stageId)}`);
  await api(`/v1/tasks/${state.taskId}/stages/${stageId}/execute`, {
    method: "POST",
    body: JSON.stringify({ expected_revision: row?.stage_revision, rerun: Boolean(rerun) }),
  });
  await refresh();
  focusStage(stageId);
  flash("");
}

$("files").addEventListener("change", async (event) => {
  state.files = [];
  for (const file of event.target.files) {
    const base64 = await readBase64(file);
    state.files.push({ name: file.name, base64 });
  }
  $("file-count").textContent = state.files.length ? `${state.files.length} 张` : "未选择";
});

$("receive").addEventListener("click", () => receive().catch((error) => flash(error.message, true)));
$("clear-run").addEventListener("click", () => clearLastRun());
$("run-all").addEventListener("click", () => {
  flash("正在执行全流程");
  api(`/v1/tasks/${state.taskId}/run-all`, { method: "POST" })
    .then(() => {
      if (!state.taskId) return;
      state.stage = "FINALIZE";
      return refresh();
    })
    .then(() => {
      const busy = state.snapshot?.active_run || state.stages.some((item) => item.status === "RUNNING");
      if (!busy) flash("");
    })
    .catch((error) => flash(error.message, true));
});

function focusStage(stageId) {
  state.stage = stageId;
  const order = STAGES.map(([id]) => id);
  const afterCrop = order.indexOf(stageId) >= order.indexOf("CROP");
  const usable = cropLabels().some((label) => label.roi_ref);
  state.view = afterCrop && usable ? "crop" : "raw";
  renderRail();
  renderSummary();
  renderLabels();
  draw();
}

$("stages").addEventListener("click", (event) => {
  const run = event.target.closest("[data-run]");
  const card = event.target.closest("[data-stage]");
  if (run) {
    const row = state.stages.find((item) => item.stage_id === run.dataset.run);
    const rerun = row && ["COMPLETED", "SKIPPED", "FAILED", "STALE"].includes(row.status);
    runStage(run.dataset.run, rerun).catch((error) => flash(error.message, true));
    return;
  }
  if (card) {
    focusStage(card.dataset.stage);
  }
});

$("views").addEventListener("click", (event) => {
  const button = event.target.closest("[data-view]");
  if (!button || button.disabled) return;
  state.view = button.dataset.view;
  renderLabels();
  draw();
});

$("labels").addEventListener("click", (event) => {
  const button = event.target.closest("[data-label]");
  if (!button) return;
  state.labelId = button.dataset.label;
  const item = cropCards().find((card) => cardKey(card) === state.labelId);
  state.view = item?.roi_ref ? "crop" : "raw";
  renderLabels();
  draw();
});

$("thumbs").addEventListener("click", (event) => {
  const button = event.target.closest("[data-image]");
  if (!button) return;
  state.imageIndex = Number(button.dataset.image);
  drawThumbs();
  renderLabels();
  draw();
});

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((item) => item.classList.remove("on"));
    button.classList.add("on");
    const summary = button.dataset.tab === "summary";
    $("summary").classList.toggle("hidden", !summary);
    $("json").classList.toggle("hidden", summary);
  });
});

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

api("/v1/health")
  .then((health) => {
    $("service-text").textContent = "服务正常";
    const detect = health.detector === "missing" ? "模型未就位" : health.detector === "fault" ? (health.detector_error || "模型清单不匹配") : "已就绪";
    $("env-body").innerHTML = [
      `标签检测：${detect}`,
      `OCR：${health.ocr_base_url || health.ocr || "-"}`,
      `字段模型：${health.vlm_model || "-"} · ${health.vlm_base_url || "-"}`,
    ].join("<br />");
  })
  .catch(() => {
    $("service").classList.add("down");
    $("service-text").textContent = "服务离线";
    $("env-body").textContent = "无法读取";
  });

renderRail();
renderSummary();
renderLabels();
setInterval(async () => {
  if (!state.taskId) return;
  const busy = state.snapshot?.active_run || state.stages.some((item) => item.status === "RUNNING");
  if (!busy) return;
  try {
    await refresh();
  } catch {
    return;
  }
  const stillBusy = state.snapshot?.active_run || state.stages.some((item) => item.status === "RUNNING");
  if (!stillBusy && $("caption").textContent.startsWith("正在执行")) flash("");
}, 1200);
