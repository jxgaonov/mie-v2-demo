let STAGES = [
  ["RECEIVE", "收图"],
  ["QUALITY", "图片质量"],
  ["DETECT", "标签检测"],
  ["CROP", "标签裁剪"],
  ["OCR", "OCR 识别"],
  ["EXTRACT", "字段抽取"],
  ["PARSEQ", "局部重读"],
  ["FIELD_VLM", "字段补读"],
  ["STK_CODES", "STK 读码"],
  ["PPR_CODES", "PPR 读码"],
  ["FINALIZE", "生成识别结果"],
];

const STAGE_ENGINES = {
  OCR: ["ocr"],
  FIELD_VLM: ["vlm"],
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
  MATCH: ["通过", "ok"],
  MISMATCH: ["不一致", "err"],
  REVIEW: ["须复核", "warn"],
  CONFLICT: ["证据冲突", "warn"],
  NOT_FOUND: ["未找到", "warn"],
  AMBIGUOUS: ["待确认", "warn"],
  RECOGNIZED: ["已识别", ""],
  SKIPPED: ["已跳过", ""],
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
  clientTiming: null,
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

function engineBadges(id) {
  const stage = state.stages.find((item) => item.stage_id === id);
  if (id === "EXTRACT") {
    const labels = stage?.outputs?.labels || [];
    const entries = [...new Set(labels.map((item) => item.route?.entry).filter(Boolean))];
    if (entries.length) {
      return entries.map((entry) => `<i class="eng ${entry === "VLM" ? "vlm" : "ocr"}">${entry}</i>`).join("");
    }
    if (stage?.reason === "QR_ONLY") return `<i class="eng idle">跳过</i>`;
    return "";
  }
  if (id === "PARSEQ") {
    if (stage?.reason === "NO_ELIGIBLE_LINES") return `<i class="eng idle">无需重读</i>`;
    if (stage?.status === "COMPLETED") return `<i class="eng ocr">重读</i>`;
    return "";
  }
  if (id === "FIELD_VLM") {
    if (stage?.reason === "VLM_NOT_NEEDED") return `<i class="eng idle">无需补证</i>`;
    if (!stage || stage.status === "BLOCKED" || stage.status === "READY") return "";
  }
  return (STAGE_ENGINES[id] || []).map((engine) => `<i class="eng ${engine}">${ENGINE_LABEL[engine]}</i>`).join("");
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
    const badges = engineBadges(id);
    return `<li class="row${state.stage === id ? " active" : ""}" data-stage="${id}">
      <span class="idx">${index + 1}</span>
      <span class="name"><span class="nt">${title}</span>${badges}</span>
      <span class="st ${tone}">${label}</span>
      <span class="ms">${fmtMs(stageElapsed(id, row))}</span>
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
function stageElapsed(stageId, row) {
  const published = (state.task?.process_info?.stages || []).find((item) => item.stage_id === stageId);
  if (published) return published.elapsed_ms;
  if (!row || ["SKIPPED", "BLOCKED", "READY", "STALE"].includes(row.status)) return null;
  return row.execution_ms ?? null;
}

function renderTotal() {
  const info = state.task?.process_info;
  const ms = info?.timing_mode === "run_all_wall_clock" ? info.total_time_ms : null;
  $("rail-total").classList.toggle("hidden", ms == null);
  $("rail-total-value").textContent = ms == null ? "" : fmtMs(ms);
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
  const image = sourceImages()[state.imageIndex];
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
  if (item.supplier_crop_fallback && item.crop_status === "READY") {
    return "标签裁剪失败，已改用整图识别";
  }
  if (item.geometry_reason && item.geometry_source === "SAFE_RECT" && item.crop_status === "READY") {
    return "检测框裁剪，可继续识别";
  }
  if (item.geometry_source === "FULL_IMAGE" && item.crop_status === "READY") {
    return "整图识别";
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
  const image = sourceImages()[state.imageIndex];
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
  const originX = (canvas.width - w) / 2;
  const originY = (canvas.height - h) / 2;
  ctx.drawImage(bitmap, originX, originY, w, h);
  paintPolys(ctx, payload, image, scale, originX, originY);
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
  const originX = (canvas.width - w) / 2;
  const originY = (canvas.height - h) / 2;
  ctx.drawImage(bitmap, originX, originY, w, h);
  ctx.strokeStyle = "#c9d0d8";
  ctx.lineWidth = 1;
  ctx.strokeRect(originX + 0.5, originY + 0.5, w - 1, h - 1);
  paintCropFields(ctx, label, bitmap.width, bitmap.height, scale, originX, originY);
}

function paintPolys(ctx, payload, image, scale = 1, originX = 0, originY = 0) {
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
      const x = originX + point[0] * scale;
      const y = originY + point[1] * scale;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
    if (text) {
      ctx.fillStyle = color;
      ctx.fillText(text, originX + poly[0][0] * scale, Math.max(12, originY + poly[0][1] * scale - 4));
    }
  });
}

function applyHomography(matrix, x, y) {
  if (!matrix || matrix.length !== 9) return null;
  const z = matrix[6] * x + matrix[7] * y + matrix[8];
  if (!Number.isFinite(z) || Math.abs(z) < 1e-12) return null;
  const rx = (matrix[0] * x + matrix[1] * y + matrix[2]) / z;
  const ry = (matrix[3] * x + matrix[4] * y + matrix[5]) / z;
  if (!Number.isFinite(rx) || !Number.isFinite(ry)) return null;
  return [rx, ry];
}

function transformQuad(matrix, quad) {
  const out = [];
  for (const point of quad) {
    const mapped = applyHomography(matrix, point[0], point[1]);
    if (!mapped) return null;
    out.push(mapped);
  }
  return out;
}

function quadOnBitmap(quad, width, height) {
  if (!quad || quad.length < 4 || !width || !height) return false;
  const cx = quad.reduce((sum, point) => sum + point[0], 0) / quad.length;
  const cy = quad.reduce((sum, point) => sum + point[1], 0) / quad.length;
  return cx >= -2 && cy >= -2 && cx <= width + 2 && cy <= height + 2;
}

function paintFieldQuads(ctx, quads, labelText, scale, originX, originY, color = "#0b6b4f") {
  ctx.lineWidth = 2;
  ctx.font = "12px Segoe UI";
  quads.forEach((quad) => {
    if (!quad || quad.length < 4) return;
    ctx.strokeStyle = color;
    ctx.beginPath();
    quad.forEach((point, index) => {
      const x = originX + point[0] * scale;
      const y = originY + point[1] * scale;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fillText(labelText, originX + quad[0][0] * scale, Math.max(12, originY + quad[0][1] * scale - 4));
  });
}

function supplierFieldRows(labelId, rawImageId) {
  return (state.task?.supplier_label || []).find(
    (entry) => entry.label_id === labelId && (!rawImageId || entry.raw_image_id === rawImageId),
  );
}

function paintCropFields(ctx, label, bitmapWidth, bitmapHeight, scale, originX, originY) {
  if (!label?.label_id || (label.role !== "supplier" && label.role_hint !== "supplier")) return;
  const row = supplierFieldRows(label.label_id, label.raw_image_id);
  if (!row) return;
  const matrix = label.raw_to_roi;
  (row.label_info || []).forEach((field) => {
    const name = FIELD_LABEL[field.key] || field.key;
    const tag = field.derivation?.computed ? "推算依据" : name;
    const color = field.derivation?.computed ? "#6b4c0b" : "#0b6b4f";
    const quads = [];
    (field.text_regions || []).forEach((quad) => {
      const mapped = matrix ? transformQuad(matrix, quad) : quad;
      if (mapped && quadOnBitmap(mapped, bitmapWidth, bitmapHeight)) quads.push(mapped);
    });
    paintFieldQuads(ctx, quads, tag, scale, originX, originY, color);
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
  storage_condition: "贮存条件",
  weighing: "称重",
  manufacturer: "生产商",
  importer: "进口商",
  origin: "产地",
  gross_weight: "毛重",
  order_no: "订单号",
};

const FIELD_REASON = {
  VALUE_MISSING: "有锚词但没有值",
  FORMAT_INVALID: "值格式不能采纳",
  FIELD_ROLE_UNCONFIRMED: "角色未确认",
  FIELD_OCCLUDED: "字段被遮挡",
  BELOW_THRESHOLD: "置信度不足",
  NOT_FOUND: "未找到",
  NEEDS_HUMAN_REVIEW: "须人工复核，不得视为与标签完全一致",
  NO_VALUE: "没有值",
  FIELD_PREFIX_REJECTED: "前缀已拒绝",
  TITLE_CLUE: "仅有标题线索",
  FIELD_CONFLICT: "读数冲突",
  BATCH_EVIDENCE_CONFLICT: "批次读数冲突",
  DIAGNOSTIC_BACKGROUND: "背景行",
  VLM_UNVERIFIED: "补读尚未验证",
  UNIT_MISSING: "单位缺失",
  DATE_POLICY_UNCONFIRMED: "日期口径未确认",
  START_UNCONFIRMED: "起算条件不明",
  PRODUCTION_DATE_CONFLICT: "生产日期冲突",
  AMBIGUOUS_DURATION: "保质期无法换算",
  EXPIRY_DATE_CONFLICT: "直读与推算冲突",
  UIE_EMPTY: "UIE 无返回",
  UIE_FIELD_MISSING: "UIE 缺字段",
  UIE_OFFSET_INVALID: "原文位置对不上",
  UIE_SCORE_MISSING: "UIE 分数缺失",
  UIE_LOW_SCORE: "UIE 分数不足",
  UIE_GAP: "UIE 需要补证",
};

const LAYOUT_PAIRING_REASON = {
  SAME_LAYOUT_ROW: "仅锚点几何行取值，未纵向拼接",
  ANCHOR_NEXT_LINE: "锚点在下一几何行续读",
  VALUE_CELL_ABOVE: "同值格上一行右列已前置拼接",
  VALUE_CELL_BELOW: "同值列下一行右列已后续拼接",
  REJECT_SUFFIX_WEIGHT: "续行片段为重量/规格，已拒绝",
  REJECT_LEFT_QUANTITY_LABEL: "下一行左列为数量/净含量，已拒绝拼接",
  REJECT_LEFT_LABEL_ROW: "下一行左列有独立字段标签，已拒绝拼接",
  REJECT_LEFT_FIELD_ROW: "下一行左列为其它业务字段，已拒绝拼接",
  NO_STITCH: "尝试纵向拼接但未改变取值",
  REJECT_GAP_TOO_LARGE: "上一行间距过大，非同格换行",
  REJECT_X_MISALIGN: "上一行值区横向未对齐",
  REJECT_LEFT_ANCHOR: "上一行左列有新字段锚词，停止拼接",
  REJECT_CAPTION: "上一行为值区小标题，已拒绝拼接",
  REJECT_FRAGMENT_ANCHOR: "上行片段含字段锚词，已拒绝",
  REJECT_NO_UPPER_VALUE: "上一行右列无可用片段",
  REJECT_NO_ROW: "缺少可比较的上下行",
  REJECT_ROW_OVERLAP: "上下行框重叠异常",
  REFINE_DROP_BLOCKS: "已剔除误并入的小标题块",
  REFINE_STRIP_PREFIX: "已去掉冒号前的说明文字",
  STITCH_ATTEMPT: "已检查值格纵向拼接",
  STITCH_UNCERTAIN: "跨行关系未确认，已暂缓拼接并待局部 OCR 复核",
};

function layoutPairingText(code) {
  if (!code) return "";
  return LAYOUT_PAIRING_REASON[code] || code;
}

const DECISION_LABEL = { ACCEPTED: "采纳", REJECTED: "拒绝", CONFLICT: "冲突" };

const ROUTE_TEXT = {
  NO_ELIGIBLE_LINES: "无需局部重读",
  PARSEQ_DISABLED: "局部重读已关闭",
  VLM_NOT_NEEDED: "无需补证",
  VLM_DISABLED: "字段补证开关未启用",
  VLM_TIMEOUT: "补证超时",
  VLM_EMPTY: "补证没有返回可采纳字段",
  VLM_NO_VISIBLE_CLUE: "没有可见证据，未调用补证",
  VLM_IMAGE_QUOTA: "同一原图只补读一个标签",
  VLM_BUDGET_EXHAUSTED: "补证预算不足",
  VLM_QUEUE_FULL: "补证队列已满",
  VLM_UNVERIFIED: "补证结果尚未核验",
  VLM_ROLE_UNCONFIRMED: "角色无法确认",
  VLM_PREFIX_UNRECOGNIZED: "前缀未识别",
  VLM_LINE_BIND_FAILED: "同行绑定失败",
  VLM_ROLE_MISMATCH: "字段角色不符",
  VLM_PROVISIONAL: "暂采纳，须人工复核",
  VLM_BLOCK_ID_INVALID: "OCR 块编号无效",
  VLM_QUEUE_TIMEOUT: "排队超时，未发起补证",
  VLM_CONNECT_FAILED: "补证服务连接失败",
  VLM_HTTP_ERROR: "补证服务返回错误",
  VLM_MODEL_MISSING: "补证模型不可用",
  VLM_TRUNCATED: "补证输出被截断",
  VLM_CALL_FAILED: "补证调用失败",
  VLM_IMAGE_QUOTA_USED: "同一原图配额已用",
  VLM_FIELD_AMBIGUOUS: "同一字段多项，已放弃",
  VLM_FIELD_REJECTED: "字段未通过验收",
  VLM_QUOTE_MISMATCH: "引文对不上字段值",
  VLM_QUOTE_REGION: "引文不在该位置",
  VLM_OCCLUDED: "位置落在遮挡区",
  VLM_OUTSIDE_VISIBLE: "位置不在可见区",
  QR_ONLY: "纯扫码，已跳过文字识别",
  NO_SUPPLIER_ROI: "没有供应商标签",
  GATE_FAILED: "OCR 准入未通过，直接识别",
  UIE_LOW_SCORE: "UIE 字段分数低，补证",
  UIE_FIELD_MISSING: "UIE 字段缺失，补证",
  UIE_SCORE_MISSING: "UIE 没有有效分数，补证",
  UIE_OFFSET_INVALID: "UIE 位置无效，补证",
  UIE_ENGINE_UNAVAILABLE: "UIE 未配置，补证",
  UIE_TIMEOUT: "UIE 超时，补证",
  UIE_RESPONSE_INVALID: "UIE 响应异常，补证",
  UIE_GAP: "UIE 缺证，补证",
  UIE_EMPTY: "UIE 没有结果，补证",
  LAYOUT_MODE_OFF: "版式模型未启用",
  LAYOUT_UNSUPPORTED_OR_UNCERTAIN: "版式不支持",
  LAYOUT_STRUCTURE_LOW: "版式结构不足",
  LOW_CONFIDENCE: "OCR 置信度不足",
  EMPTY_OCR: "没有可用 OCR 文本",
  LARGE_OCCLUSION: "遮挡过大",
  ROI_UNAVAILABLE: "没有安全取证区域",
  SUPPLIER_FULL_IMAGE_FALLBACK: "供应商标签已改用整图识别",
  IMAGE_RETAKE: "需要重拍",
  ACCEPTED: "已返回可核对字段",
  NONE: "无需补证",
};

const ENTRY_LABEL = { UIE: "进入 UIE", VLM: "直接进入 VLM" };

function reasonText(code) {
  if (!code) return "\u2014";
  return ROUTE_TEXT[code] || FIELD_REASON[code] || code;
}

const esc = (text) =>
  String(text).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));

function fieldDecisions(labelId, field) {
  if (field.decisions) return field.decisions;
  const resolved = state.stages.find((item) => item.stage_id === "FINALIZE")?.outputs?.resolved || {};
  const match = (resolved[labelId] || []).find((item) => item.key === field.key);
  return (match?.candidates || [])
    .filter((item) => item.acceptance)
    .map((item) => ({
      value_raw: item.value_raw,
      acceptance: item.acceptance,
      reason: item.reason,
      source: item.engine || item.source,
      role_basis: item.role_basis,
      derivation: item.derivation,
    }));
}

function decisionLines(labelId, field) {
  const decisions = fieldDecisions(labelId, field);
  if (!decisions.length && !(field.derivation && field.derivation.computed)) return "";
  const calcOnly = !decisions.length
    ? `<li class="fwarn">${esc(`推算 ${field.derivation.production_date || ""} + ${field.derivation.shelf_life_raw || ""} → ${field.derivation.computed}`)}</li>`
    : "";
  return calcOnly + decisions
    .map((item) => {
      const label = DECISION_LABEL[item.acceptance] || item.acceptance || "";
      const why = item.reason ? ` · ${reasonText(item.reason)}` : "";
      const via = [item.source, item.role_basis].filter(Boolean).join(" / ");
      const calc = item.derivation && item.derivation.computed
        ? ` · 推算 ${item.derivation.production_date || ""} + ${item.derivation.shelf_life_raw || ""} → ${item.derivation.computed}`
        : "";
      return `<li class="fwarn">${esc(item.value_raw || "—")} · ${esc(label)}${via ? ` · ${esc(via)}` : ""}${esc(why)}${esc(calc)}</li>`;
    })
    .join("");
}

function displayFields(entry) {
  const known = new Map((entry.label_info || []).map((field) => [field.key, field]));
  const missing = new Set(entry.missing_fields || []);
  return Object.keys(FIELD_LABEL).map((key) => {
    if (known.has(key)) return known.get(key);
    if (missing.has(key)) return { key, value: null, warning: "NOT_FOUND" };
    return { key, value: null };
  });
}

function fieldBlocks() {
  const groups = (state.task?.supplier_label || []).filter((entry) => entry.label_id);
  if (!groups.length) return "";
  const shown = groups.map((entry) => ({ entry, fields: displayFields(entry) }));
  const all = shown.flatMap((item) => item.fields);
  const read = all.filter((item) => item.value != null && item.value !== "").length;
  const multi = groups.length > 1;

  const list = (entry, items) =>
    `<ul class="fields">${items
      .map((field) => {
        const has = field.value != null && field.value !== "";
        const conf = field.confidence != null ? `${Math.round(field.confidence * 100)}%` : "";
        const source = has ? field.source || "" : "";
        const emptyText = field.warning === "NOT_FOUND" ? "未找到" : "未识别";
        const reviewTag = field.human_review_required || field.field_status === "PROVISIONAL" ? " · 待复核" : "";
        const reason = field.warning && field.warning !== "NOT_FOUND" ? FIELD_REASON[field.warning] || field.warning : "";
        const layoutWhy = field.layout_pairing_reason
          ? `<li class="fwarn">布局配对 · ${esc(layoutPairingText(field.layout_pairing_reason))}</li>`
          : "";
        return `<li class="fld${has ? "" : " miss"}">
          <span class="fk">${FIELD_LABEL[field.key] || field.key}</span>
          <span class="fv">${has ? esc(field.value) : emptyText}</span>
          <span class="fc">${esc([source, conf].filter(Boolean).join(" ") + reviewTag)}</span>
        </li>${layoutWhy}${reason ? `<li class="fwarn">${esc(reason)}</li>` : ""}${decisionLines(entry.label_id, field)}`;
      })
      .join("")}</ul>`;

  const body =
    (multi
      ? shown.map((item) => `<div class="fgroup">${esc(item.entry.label_id || "标签")}</div>${list(item.entry, item.fields)}`).join("")
      : list(shown[0].entry, shown[0].fields));

  const extracted = state.stages.find((item) => item.stage_id === "EXTRACT")?.outputs?.labels || [];
  const notes = extracted.flatMap((entry) =>
    (entry.candidates || [])
      .filter((cand) => String(cand.role_basis || "").startsWith("OBSERVATION"))
      .map((cand) => ({ key: cand.key, text: cand.value_raw })),
  );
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

  return `<section class="sec"><h2>已识别字段<span class="tally">${read} / ${all.length}</span></h2>${body}${observed ? `<h2 class="sub">可见观察</h2>${observed}` : ""}</section>`;
}

function summaryBlocks() {
  const stage = state.stages.find((item) => item.stage_id === state.stage);
  const task = state.task || {};
  const images = sourceImages();
  const taskStatus = state.taskId
    ? statusOf(task.task_status || state.snapshot?.task_status)
    : ["未收图", ""];
  const stageStatus = statusOf(stage?.status || "BLOCKED");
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
    ["耗时", fmtMs(stageElapsed(state.stage, stage)) || "\u2014"],
    ["说明", reasonText(stage?.reason)],
    ...clientTimingRows(),
  ])}</section>`);

  if (task.verification_status || order.order_id || order.material || order.batch) {
    const verify = task.verification_status ? (VERIFY[task.verification_status] || [task.verification_status, ""]) : null;
    const extra = [];
    if (order.order_id) extra.push(["订单", `${order.order_id} · ${order.order_line_id ?? "\u2014"}`]);
    const material = order.material;
    const batch = order.batch;
    if (material?.status) extra.push(["物料", `${(VERIFY[material.status] || [material.status])[0]}${material.observed ? ` · ${material.observed}` : ""}`, (VERIFY[material.status] || [])[1]]);
    if (batch?.status) extra.push(["批次", `${(VERIFY[batch.status] || [batch.status])[0]}${batch.observed ? ` · ${batch.observed}` : ""}`, (VERIFY[batch.status] || [])[1]]);
    blocks.push(`<section class="sec"><h2>核验结论</h2>${rows([
      ["结论", verify ? verify[0] : "\u2014", verify ? verify[1] : ""],
      ...extra,
    ])}</section>`);
  }

  const detected = detectRows();
  if (detected) blocks.push(detected);
  const quality = qualityRows();
  if (quality) blocks.push(quality);
  blocks.push(fieldBlocks());
  const checks = layoutRows();
  if (checks) blocks.push(checks);

  if (warnings.length) {
    blocks.push(`<section class="sec"><h2>提示</h2>${warnings.map((text) => `<div class="note">${text}</div>`).join("")}</section>`);
  }

  return blocks.join("");
}

function clientTimingRows() {
  const timing = state.clientTiming;
  if (!timing || timing.stageId !== state.stage) return [];
  const text = (value) => (value == null ? "—" : `${Math.round(value)} ms`);
  return [
    ["点击到状态", text(timing.statusMs)],
    ["点击到裁剪图", text(timing.roiMs)],
  ];
}

function qualityRows() {
  if (state.stage !== "QUALITY") return "";
  const images = (state.stages.find((item) => item.stage_id === "QUALITY")?.outputs?.images || []).filter(sameImage);
  if (!images.length) return "";
  const body = images
    .map((item) => {
      const hint = item.retake_hint || item.diagnostics?.recompute_reason || item.diagnostics?.source || "—";
      const work = item.work_image?.ref ? "工作图已保存" : "工作图未保存";
      const defects = (item.defects || []).map((defect) => defect.code).join("、") || "无缺陷";
      return `<li class="fld"><span class="fk">${esc(item.quality_status || "—")}</span><span class="fv">${esc(hint)} · ${work}</span><span class="fc">${esc(defects)}</span></li>`;
    })
    .join("");
  return `<section class="sec"><h2>图片质量</h2><ul class="fields">${body}</ul></section>`;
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
  if (!state.taskId) return "";
  const extract = state.stages.find((item) => item.stage_id === "EXTRACT");
  const vlm = state.stages.find((item) => item.stage_id === "FIELD_VLM");
  const parseq = state.stages.find((item) => item.stage_id === "PARSEQ");
  if (!extract || extract.status === "BLOCKED" || extract.status === "READY") {
    return `<section class="sec"><h2>文字分流</h2><div class="note">无执行记录</div></section>`;
  }
  if (extract.reason === "QR_ONLY") {
    return `<section class="sec"><h2>文字分流</h2><div class="note">纯扫码，已跳过文字识别</div></section>`;
  }
  const labels = extract.outputs?.labels || [];
  if (!labels.length) {
    return `<section class="sec"><h2>文字分流</h2><div class="note">${esc(reasonText(extract.reason))}</div></section>`;
  }
  const plans = (vlm?.outputs?.observations || []).filter((item) => item.trigger);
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
      if (!route.gates) {
        return `<h2 class="sub">${esc(item.label_id || "")}</h2><div class="note">无执行记录</div>`;
      }
      const plan = plans.find((row) => row.label_id === item.label_id);
      const verified = state.stages.find((row) => row.stage_id === "FINALIZE");
      const gates = (route.gates || [])
        .map(
          (gate) => `<li class="fld">
          <span class="fk">${esc(gate.label || gate.gate_id)}</span>
          <span class="fv">${gate.status} · 观测 ${esc(plain(gate.observed))} · 门槛 ${esc(plain(gate.expected))}</span>
          <span class="fc">${esc(reasonText(gate.reason))}</span>
        </li>`,
        )
        .join("");
      const scores = (route.uie_scores || [])
        .map((score) => {
          const probability = score.probability == null ? "—" : Number(score.probability).toFixed(2);
          return `<li class="fld"><span class="fk">${FIELD_LABEL[score.key] || score.key}</span><span class="fv">${esc(probability)} · ${esc(score.status || "")}</span><span class="fc">${esc(reasonText(score.reason))}</span></li>`;
        })
        .join("");
      const supplement = (route.vlm_fields || []).map((key) => FIELD_LABEL[key] || key).join("、") || "无";
      const returned = (plan?.returned_fields || []).map((key) => FIELD_LABEL[key] || key).join("、") || "无";
      const requestedKeys = new Set(plan?.requested_fields || route.vlm_fields || []);
      const adoptedFromVerify = (verified?.outputs?.evidence || [])
        .filter((row) => row.label_id === item.label_id && row.acceptance === "ACCEPTED" && row.key && requestedKeys.has(row.key))
        .map((row) => row.key);
      const adoptedKeys = verified?.status === "COMPLETED" ? adoptedFromVerify : plan?.eligible_fields || plan?.adopted_fields || [];
      const adopted = [...new Set(adoptedKeys)].map((key) => FIELD_LABEL[key] || key).join("、") || "无";
      const diagnostics = (plan?.field_diagnostics || [])
        .map((row) => `${FIELD_LABEL[row.key] || row.key || "字段"} ${reasonText(row.code)}`)
        .join("、") || "无";
      const vlmState = plan?.outcome
        || (!vlm || vlm.status === "BLOCKED" || vlm.status === "READY" ? "无执行记录" : reasonText(vlm.reason));
      const trigger = route.entry === "UIE" && !(route.vlm_fields || []).length ? "NONE" : plan?.trigger || route.vlm_reason;
      const rejected = (plan?.rejections || [])
        .map((item) => `${FIELD_LABEL[item.key] || item.key || "字段"} ${reasonText(item.code)}`)
        .join("、") || "无";
      const localOcr = plan?.local_ocr_ms == null ? "—" : `${plan.local_ocr_ms} ms`;
      return `<h2 class="sub">${esc(item.raw_image_id || "")} · ${esc(item.label_id || "")}</h2>${rows([
        ["路径", ENTRY_LABEL[route.entry] || route.entry || "—"],
        ["规则", esc(route.rules_version || "—")],
        ["提示词", esc(plan?.prompt_version || "—")],
        ["触发", reasonText(trigger)],
        ["请求字段", supplement],
        ["调度", `${reasonText(vlmState)} · ${plan?.dispatch_state || "—"}`],
        ["耗时", `排队 ${plan?.queue_ms ?? "—"} / 推理 ${plan?.inference_ms ?? "—"} / 复读 ${localOcr}`],
        ["返回", returned],
        ["采纳", adopted],
        ["拒绝", rejected],
        ["诊断", diagnostics],
      ])}<ul class="fields">${gates}</ul>${scores ? `<h2 class="sub">UIE 分数</h2><ul class="fields">${scores}</ul>` : ""}`;
    })
    .join("");
  const parseqText = !parseq || parseq.status === "BLOCKED" || parseq.status === "READY"
    ? "无执行记录"
    : parseq.reason === "NO_ELIGIBLE_LINES"
      ? "不适用"
      : `${reasonText(parseq.reason)} · 重读 ${(parseq.outputs?.reads || []).length} 条 · 调度 ${(parseq.dispatches || []).map((item) => item.state || item.reason || "—").join("、") || "无"}`;
  const trace = labels.flatMap((item) => (item.route || {}).field_trace || []);
  const layoutTrace = labels.flatMap((item) => {
    const extract = state.stages.find((row) => row.stage_id === "EXTRACT")?.outputs?.labels || [];
    const row = extract.find((entry) => entry.label_id === item.label_id);
    return (row?.candidates || [])
      .filter((cand) => cand.key === "material_name" && cand.layout_pairing_trace)
      .flatMap((cand) =>
        (cand.layout_pairing_trace || []).map((step) => ({
          label_id: item.label_id,
          value_raw: cand.value_raw,
          ...step,
        })),
      );
  });
  const traceHtml = trace.length
    ? `<h2 class="sub">字段归因</h2><table class="tbl"><thead><tr><th>字段</th><th>层</th><th>原因</th></tr></thead><tbody>${trace
        .map((row) => `<tr><td>${esc(FIELD_LABEL[row.key] || row.key)}</td><td>${esc(row.layer || "—")}</td><td>${esc(row.reason || "—")}</td></tr>`)
        .join("")}</tbody></table>`
    : "";
  const layoutTraceHtml = layoutTrace.length
    ? `<h2 class="sub">品名布局配对</h2><table class="tbl"><thead><tr><th>标签</th><th>步骤</th><th>说明</th><th>片段</th></tr></thead><tbody>${layoutTrace
        .map(
          (row) => `<tr>
          <td>${esc((row.label_id || "").slice(0, 8))}</td>
          <td>${esc(layoutPairingText(row.code) || row.code || "—")}</td>
          <td>${esc(row.detail || "—")}</td>
          <td>${esc(row.fragment || row.preview || row.removed || row.after || "—")}</td>
        </tr>`,
        )
        .join("")}</tbody></table>`
    : "";
  return `<section class="sec"><h2>文字分流</h2>${body}<h2 class="sub">局部重读</h2><div class="note">${esc(parseqText)}</div>${traceHtml}${layoutTraceHtml}</section>`;
}

function renderSummary() {
  const task = state.task || {};
  $("summary").innerHTML = summaryBlocks();
  $("json").textContent = JSON.stringify(task, null, 2);
  const [label] = statusOf(task.task_status || state.snapshot?.task_status);
  $("task-pill").textContent = state.taskId ? `${label} · ${state.taskId.slice(0, 8)}` : "未收图";
}

function sourceImages() {
  const quality = state.stages.find((item) => item.stage_id === "QUALITY")?.outputs?.images || [];
  const receive = state.stages.find((item) => item.stage_id === "RECEIVE")?.outputs?.images || [];
  const rows = (quality.length ? quality : receive).filter((item) => item?.raw_image_id);
  const meta = imageMeta();
  if (rows.length) {
    return rows
      .slice()
      .sort((a, b) => (a.image_index ?? 0) - (b.image_index ?? 0))
      .map((item) => {
        const found = meta.get(item.raw_image_id) || {};
        const size = item.normalized_raw?.size || [item.width, item.height];
        return {
          raw_image_id: item.raw_image_id,
          image_index: item.image_index,
          width: size[0] || found.width,
          height: size[1] || found.height,
          normalized_ref: item.normalized_raw?.ref || item.normalized_ref || found.normalized_ref,
        };
      });
  }
  const published = state.task?.images || [];
  if (published.some((item) => item.label_id)) {
    const sheets = [];
    for (const item of published) {
      if (sheets.some((row) => row.raw_image_id === item.raw_image_id)) continue;
      const found = meta.get(item.raw_image_id) || {};
      sheets.push({
        raw_image_id: item.raw_image_id,
        image_index: item.image_index,
        width: found.width,
        height: found.height,
        normalized_ref: found.normalized_ref,
      });
    }
    return sheets;
  }
  return published.map((image) => {
    const found = meta.get(image.raw_image_id) || {};
    return {
      ...image,
      width: image.width || found.width,
      height: image.height || found.height,
      normalized_ref: image.normalized_ref || found.normalized_ref,
    };
  });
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
  if (Array.isArray(snapshot.catalog) && snapshot.catalog.length) {
    STAGES = snapshot.catalog.map((item) => [item.stage_id, item.name]);
  }
  state.task = task;
  if (state.clientTiming && state.clientTiming.statusMs == null) {
    state.clientTiming.statusMs = performance.now() - state.clientTiming.click;
  }
  await loadBlobs();
  if (state.clientTiming && state.clientTiming.roiMs == null) {
    const ready = cropLabels().some((label) => label.roi_ref && state.blobs[label.roi_ref]);
    if (ready) state.clientTiming.roiMs = performance.now() - state.clientTiming.click;
  }
  renderRail();
  renderSummary();
  renderLabels();
  drawThumbs();
  draw();
}

async function loadBlobs() {
  state.blobs = state.blobs || {};
  const refs = [
    ...sourceImages().map((image) => image.normalized_ref),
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
  const images = sourceImages();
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
  const body = {
    image_base64: state.files.map((item) => item.base64),
    config: {
      business_type: $("business").value,
      enable_vlm_fallback: $("vlm").checked,
      qr_only: $("qr-only").checked,
    },
  };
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
  state.clientTiming = { stageId, click: performance.now(), statusMs: null, roiMs: null };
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
  state.clientTiming = { stageId: "FINALIZE", click: performance.now(), statusMs: null, roiMs: null };
  flash("正在执行全流程");
  api(`/v1/tasks/${state.taskId}/run-all`, { method: "POST" })
    .then(async () => {
      if (!state.taskId) return;
      state.stage = "FINALIZE";
      await refresh();
      const busy = state.snapshot?.active_run || state.stages.some((item) => item.status === "RUNNING");
      if (!busy) focusStage("FINALIZE");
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
    $("copy-json").classList.toggle("hidden", summary);
  });
});

let copyReset = 0;
$("copy-json").addEventListener("click", async () => {
  const button = $("copy-json");
  try {
    await copyText($("json").textContent || "");
    flashCopy(button, "已复制");
  } catch {
    flashCopy(button, "复制失败");
  }
});

function flashCopy(button, label) {
  button.textContent = label;
  clearTimeout(copyReset);
  copyReset = setTimeout(() => {
    button.textContent = "复制";
  }, 1400);
}

function copyText(text) {
  if (copyViaSelection(text)) return Promise.resolve();
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
  return Promise.reject(new Error("copy failed"));
}

function copyViaSelection(text) {
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.left = "-9999px";
  document.body.appendChild(area);
  area.focus();
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  } finally {
    area.remove();
  }
  return ok;
}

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
    if (Array.isArray(health.stages) && health.stages.length) {
      STAGES = health.stages.map((item) => [item.stage_id, item.name]);
      renderRail();
    }
    $("service-text").textContent = "服务正常";
    const detect = health.detector === "missing" ? "模型未就位" : health.detector === "fault" ? (health.detector_error || "模型清单不匹配") : "已就绪";
    $("env-body").innerHTML = [
      `标签检测：${detect}`,
      `OCR：${health.ocr_base_url || health.ocr || "-"}`,
      `字段模型：${health.vlm_model || "-"} · ${health.vlm_base_url || "-"} · ${{ missing: "未配置", unreachable: "服务不可达", model_unavailable: "模型不可用", ok: "就绪" }[health.vlm_ready] || health.vlm_ready || "-"}`,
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
