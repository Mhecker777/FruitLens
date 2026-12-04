"use strict";

const CLASS_NAMES = ["apple", "banana", "pear", "orange"];
const CLASS_COLORS = {
  apple: "#EF4444",
  banana: "#EAB308",
  pear: "#22C55E",
  orange: "#F97316",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatDate(isoString) {
  try {
    return new Date(isoString).toLocaleString("ru-RU", {
      dateStyle: "medium",
      timeStyle: "short",
    });
  } catch {
    return isoString;
  }
}

function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

class FruitCanvasRenderer {
  constructor(canvas, onHoverIndexChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onHoverIndexChange = onHoverIndexChange || (() => {});
    this.image = null;
    this.detections = [];
    this.layerMode = "boxes_labels";
    this.highlightedIndex = -1;
    this.scale = 1;
    this.offsetX = 0;
    this.offsetY = 0;

    this.canvas.addEventListener("mousemove", (ev) => this._handlePointerMove(ev));
    this.canvas.addEventListener("mouseleave", () => {
      if (this.highlightedIndex !== -1) {
        this.highlightedIndex = -1;
        this.render();
        this.onHoverIndexChange(-1);
      }
    });
  }

  load(imageUrl, detections) {
    this.detections = detections || [];
    this.highlightedIndex = -1;
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.image = img;
        this.render();
        resolve();
      };
      img.onerror = () => reject(new Error("Не удалось загрузить изображение."));
      img.src = imageUrl;
    });
  }

  setLayerMode(mode) {
    this.layerMode = mode;
    this.render();
  }

  setHighlightedIndex(idx) {
    if (this.highlightedIndex !== idx) {
      this.highlightedIndex = idx;
      this.render();
    }
  }

  _handlePointerMove(ev) {
    if (!this.image || this.layerMode === "original" || !this.detections.length) return;
    const rect = this.canvas.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const imgX = (px - this.offsetX) / this.scale;
    const imgY = (py - this.offsetY) / this.scale;

    let hit = -1;
    let bestArea = Infinity;
    this.detections.forEach((det, idx) => {
      const [x1, y1, x2, y2] = det.bbox_xyxy;
      if (imgX >= x1 && imgX <= x2 && imgY >= y1 && imgY <= y2) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) {
          bestArea = area;
          hit = idx;
        }
      }
    });

    if (hit !== this.highlightedIndex) {
      this.highlightedIndex = hit;
      this.render();
      this.onHoverIndexChange(hit);
    }
  }

  render() {
    if (!this.image || !this.ctx) return;
    const parent = this.canvas.parentElement;
    const maxW = Math.max(320, parent ? parent.clientWidth : 760);
    const maxH = parent && parent.classList.contains("modal-canvas-stage") ? 500 : 600;

    const scale = Math.min(maxW / this.image.naturalWidth, maxH / this.image.naturalHeight, 1.5);
    const drawW = Math.max(1, Math.round(this.image.naturalWidth * scale));
    const drawH = Math.max(1, Math.round(this.image.naturalHeight * scale));
    const dpr = window.devicePixelRatio || 1;

    this.canvas.style.width = `${drawW}px`;
    this.canvas.style.height = `${drawH}px`;
    this.canvas.width = Math.round(drawW * dpr);
    this.canvas.height = Math.round(drawH * dpr);

    this.scale = scale;
    this.offsetX = 0;
    this.offsetY = 0;

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, drawW, drawH);
    ctx.drawImage(this.image, 0, 0, drawW, drawH);

    if (this.layerMode === "original" || !this.detections.length) return;

    const hasFocus = this.highlightedIndex >= 0;
    this.detections.forEach((det, idx) => {
      const [rx1, ry1, rx2, ry2] = det.bbox_xyxy;
      const x1 = rx1 * scale;
      const y1 = ry1 * scale;
      const w = (rx2 - rx1) * scale;
      const h = (ry2 - ry1) * scale;
      const color = CLASS_COLORS[det.class_name] || "#2563EB";
      const isFocused = idx === this.highlightedIndex;

      ctx.save();
      ctx.globalAlpha = hasFocus && !isFocused ? 0.32 : 1.0;

      // Dark outer stroke + class-colored bounding box
      ctx.lineWidth = isFocused ? 5 : 3.5;
      ctx.strokeStyle = "#0F172A";
      ctx.strokeRect(x1, y1, w, h);

      ctx.lineWidth = isFocused ? 3.2 : 2.2;
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, w, h);

      if (isFocused) {
        ctx.fillStyle = `${color}28`;
        ctx.fillRect(x1, y1, w, h);
      }

      if (this.layerMode === "boxes_labels") {
        const label = `${det.class_name} · ${Math.round(det.confidence * 100)}%`;
        ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        const padX = 7;
        const boxH = 20;
        const textW = ctx.measureText(label).width;
        const pillW = textW + padX * 2;
        const pillX = Math.max(0, Math.min(drawW - pillW, x1));
        const pillY = y1 >= boxH + 3 ? y1 - boxH - 2 : y1 + 2;

        ctx.fillStyle = color;
        ctx.fillRect(pillX, pillY, pillW, boxH);
        ctx.fillStyle = "#FFFFFF";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pillX + padX, pillY + boxH / 2 + 0.5);
      }

      ctx.restore();
    });
  }
}

/* Application State */
const state = {
  nutritionRef: null,
  currentAnalyze: null,
  portionGrams: {},
  selectedIds: new Set(),
  historyFilterFruit: "",
  historyQuery: "",
  historyItems: [],
  activeModalScene: null,
};

let analyzeCanvas = null;
let modalCanvas = null;

async function fetchJson(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    let detail = `Ошибка ${resp.status}`;
    try {
      const errBody = await resp.json();
      if (errBody && errBody.detail) detail = errBody.detail;
    } catch {
      /* ignore parse error */
    }
    throw new Error(detail);
  }
  if (resp.status === 204) return null;
  return resp.json();
}

async function loadHealth() {
  try {
    const h = await fetchJson("/api/health");
    const dot = document.getElementById("health-dot");
    const txt = document.getElementById("tech-badge-text");
    const badge = document.getElementById("history-count-badge");

    dot.className = `status-dot ${h.status === "ok" ? "ok" : "degraded"}`;
    const confStr = Number(h.conf_threshold).toFixed(2);
    txt.textContent = `${h.model_name} · conf ${confStr} · ${h.device}`;
    badge.textContent = String(h.saved_scenes_count ?? 0);
  } catch {
    document.getElementById("tech-badge-text").textContent = "API недоступен";
  }
}

async function loadNutritionReference() {
  state.nutritionRef = await fetchJson("/api/nutrition/reference");
  const caption = document.getElementById("usda-source-caption");
  const fdcIds = CLASS_NAMES.map(
    (name) => `${name} #${state.nutritionRef.items[name].fdc_id}`
  ).join(", ");
  caption.textContent = `Источник: ${state.nutritionRef.source} (${fdcIds}) · База расчёта: на ${state.nutritionRef.basis_grams} г`;
}

function highlightListRow(listEl, idx) {
  listEl.querySelectorAll(".detection-row").forEach((el) => {
    el.classList.toggle("highlighted", Number(el.dataset.index) === idx);
  });
}

function renderDetectionsList(listEl, detections, renderer) {
  if (!detections.length) {
    listEl.innerHTML = '<li class="detections-empty">Объекты не обнаружены (0 рамок).</li>';
    return;
  }
  listEl.innerHTML = detections
    .map((det, idx) => {
      const [x1, y1, x2, y2] = det.bbox_xyxy.map((v) => Math.round(v));
      const pct = Math.round(det.confidence * 100);
      return `
        <li class="detection-row" data-index="${idx}">
          <span class="detection-row-left">
            <span class="class-dot dot-${escapeHtml(det.class_name)}"></span>
            <span>#${idx + 1} ${escapeHtml(det.class_name)} · ${pct}%</span>
          </span>
          <span class="detection-coords">[${x1}, ${y1}, ${x2}, ${y2}]</span>
        </li>
      `;
    })
    .join("");

  listEl.querySelectorAll(".detection-row").forEach((row) => {
    const idx = Number(row.dataset.index);
    row.addEventListener("mouseenter", () => {
      highlightListRow(listEl, idx);
      renderer.setHighlightedIndex(idx);
    });
    row.addEventListener("mouseleave", () => {
      highlightListRow(listEl, -1);
      renderer.setHighlightedIndex(-1);
    });
    row.addEventListener("click", () => {
      highlightListRow(listEl, idx);
      renderer.setHighlightedIndex(idx);
    });
  });
}

function computeNutritionClient(portionGramsMap) {
  const ref = state.nutritionRef;
  if (!ref) return null;
  const items = {};
  let totalMass = 0;
  let totalKcal = 0;
  let totalProtein = 0;
  let totalFat = 0;
  let totalCarbs = 0;
  let totalFiber = 0;

  for (const cls of CLASS_NAMES) {
    if (!(cls in portionGramsMap)) continue;
    const rawVal = Number(portionGramsMap[cls]);
    const grams = Number.isFinite(rawVal) && rawVal >= 0 ? rawVal : 0;
    const entry = ref.items[cls];
    const factor = grams / ref.basis_grams;
    const item = {
      grams,
      kcal: Math.round(entry.per_100g.kcal * factor * 10) / 10,
      protein_g: Math.round(entry.per_100g.protein_g * factor * 100) / 100,
      fat_g: Math.round(entry.per_100g.fat_g * factor * 100) / 100,
      carbs_g: Math.round(entry.per_100g.carbs_g * factor * 10) / 10,
      fiber_g: Math.round(entry.per_100g.fiber_g * factor * 10) / 10,
    };
    items[cls] = item;
    totalMass += grams;
    totalKcal += item.kcal;
    totalProtein += item.protein_g;
    totalFat += item.fat_g;
    totalCarbs += item.carbs_g;
    totalFiber += item.fiber_g;
  }

  return {
    items,
    total_mass_g: Math.round(totalMass * 100) / 100,
    total_kcal: Math.round(totalKcal * 10) / 10,
    total_protein_g: Math.round(totalProtein * 100) / 100,
    total_fat_g: Math.round(totalFat * 100) / 100,
    total_carbs_g: Math.round(totalCarbs * 10) / 10,
    total_fiber_g: Math.round(totalFiber * 10) / 10,
  };
}

function updateNutritionTotalsUI() {
  const calc = computeNutritionClient(state.portionGrams);
  if (!calc) return;
  for (const [cls, vals] of Object.entries(calc.items)) {
    const macroEl = document.getElementById(`macros-${cls}`);
    if (macroEl) {
      macroEl.innerHTML = `
        <span>Ккал: <strong>${vals.kcal.toFixed(1)}</strong></span>
        <span>Б: <strong>${vals.protein_g.toFixed(2)} г</strong></span>
        <span>Ж: <strong>${vals.fat_g.toFixed(2)} г</strong></span>
        <span>У: <strong>${vals.carbs_g.toFixed(1)} г</strong></span>
        <span>Клетч.: <strong>${vals.fiber_g.toFixed(1)} г</strong></span>
      `;
    }
  }
  document.getElementById("total-mass-g").textContent = `${calc.total_mass_g} г`;
  document.getElementById("total-kcal").textContent = calc.total_kcal.toFixed(1);
  document.getElementById("total-protein-g").textContent = `${calc.total_protein_g.toFixed(2)} г`;
  document.getElementById("total-fat-g").textContent = `${calc.total_fat_g.toFixed(2)} г`;
  document.getElementById("total-carbs-g").textContent = `${calc.total_carbs_g.toFixed(1)} г`;
  document.getElementById("total-fiber-g").textContent = `${calc.total_fiber_g.toFixed(1)} г`;
}

function renderNutritionEditor(counts) {
  const container = document.getElementById("nutrition-rows");
  const ref = state.nutritionRef;
  state.portionGrams = {};

  const detectedClasses = CLASS_NAMES.filter((cls) => (counts[cls] || 0) > 0);
  if (!detectedClasses.length) {
    container.innerHTML =
      '<p class="muted-placeholder">Объекты не обнаружены — КБЖУ сцены равно 0.</p>';
    updateNutritionTotalsUI();
    return;
  }

  container.innerHTML = detectedClasses
    .map((cls) => {
      const count = counts[cls];
      const entry = ref.items[cls];
      const avgGrams = Math.round(entry.average_fruit_grams);
      const suggested = count * avgGrams;
      state.portionGrams[cls] = 0;

      return `
        <div class="nutrition-item">
          <div class="ni-head">
            <span class="ni-title">
              <span class="class-dot dot-${cls}"></span>
              ${cls} (${count} шт.)
            </span>
            <span class="ni-fdc">FDC #${entry.fdc_id} · ${escapeHtml(entry.usda_description)}</span>
          </div>
          <div class="ni-controls">
            <label class="mass-input-wrap">
              <span>Масса порции (г):</span>
              <input
                type="number"
                class="mass-input"
                id="mass-input-${cls}"
                data-fruit="${cls}"
                min="0"
                step="1"
                value="0"
              />
            </label>
            <button
              type="button"
              class="btn btn-secondary btn-xs btn-usda-hint"
              data-fruit="${cls}"
              data-suggested="${suggested}"
            >
              Ориентир USDA (${count} × ${avgGrams} г)
            </button>
          </div>
          <div class="ni-macros" id="macros-${cls}"></div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".mass-input").forEach((input) => {
    input.addEventListener("input", () => {
      const cls = input.dataset.fruit;
      let val = Number(input.value);
      if (!Number.isFinite(val) || val < 0) {
        val = 0;
        input.value = "0";
      }
      state.portionGrams[cls] = val;
      updateNutritionTotalsUI();
    });
  });

  container.querySelectorAll(".btn-usda-hint").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cls = btn.dataset.fruit;
      const suggested = Number(btn.dataset.suggested);
      const input = document.getElementById(`mass-input-${cls}`);
      if (input) {
        input.value = String(suggested);
        state.portionGrams[cls] = suggested;
        updateNutritionTotalsUI();
      }
    });
  });

  updateNutritionTotalsUI();
}

async function handleAnalyzeFile(file) {
  if (!file) return;
  const dropzone = document.getElementById("dropzone");
  const stage = document.getElementById("canvas-stage");
  const overlay = document.getElementById("analyze-loading");
  const pickBtn = document.getElementById("btn-pick-another");

  dropzone.classList.add("hidden");
  stage.classList.remove("hidden");
  pickBtn.classList.remove("hidden");
  overlay.classList.remove("hidden");

  try {
    const formData = new FormData();
    formData.append("file", file);
    const data = await fetchJson("/api/analyze", { method: "POST", body: formData });
    state.currentAnalyze = data;

    await analyzeCanvas.load(data.preview_url, data.detections);

    document.getElementById("image-meta-bar").classList.remove("hidden");
    document.getElementById("meta-filename").textContent = data.original_filename;
    document.getElementById("meta-resolution").textContent = `${data.width} × ${data.height} px`;

    CLASS_NAMES.forEach((cls) => {
      document.getElementById(`count-${cls}`).textContent = String(data.counts[cls] || 0);
    });
    document.getElementById("badge-total-count").textContent = `Всего: ${data.total_count}`;
    document.getElementById("badge-latency").textContent = `${data.inference_ms.toFixed(1)} мс`;
    document.getElementById("detections-summary-count").textContent = String(data.detections.length);

    document
      .getElementById("empty-scene-banner")
      .classList.toggle("hidden", data.total_count > 0);

    renderDetectionsList(
      document.getElementById("detections-list"),
      data.detections,
      analyzeCanvas
    );
    renderNutritionEditor(data.counts);

    document.getElementById("scene-note").disabled = false;
    document.getElementById("btn-save-scene").disabled = false;
    showToast(`Анализ завершён: найдено ${data.total_count} объектов`, "success");
  } catch (err) {
    showToast(err.message || "Ошибка анализа изображения", "error");
    if (!state.currentAnalyze) {
      dropzone.classList.remove("hidden");
      stage.classList.add("hidden");
      pickBtn.classList.add("hidden");
    }
  } finally {
    overlay.classList.add("hidden");
  }
}

async function handleSaveScene() {
  if (!state.currentAnalyze) return;
  const saveBtn = document.getElementById("btn-save-scene");
  const noteInput = document.getElementById("scene-note");
  saveBtn.disabled = true;

  try {
    const saved = await fetchJson("/api/scenes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_id: state.currentAnalyze.upload_id,
        note: noteInput.value.trim(),
        portion_grams: state.portionGrams,
      }),
    });
    noteInput.value = "";
    state.currentAnalyze = null;
    showToast(`Сцена ${saved.id} сохранена в историю`, "success");
    await Promise.all([loadHealth(), loadHistory()]);
  } catch (err) {
    saveBtn.disabled = false;
    showToast(err.message || "Не удалось сохранить сцену", "error");
  }
}

function updateSelectedUI() {
  const count = state.selectedIds.size;
  document.getElementById("selected-count-label").textContent = String(count);
  document.getElementById("btn-export-sel-csv").disabled = count === 0;
  document.getElementById("btn-export-sel-json").disabled = count === 0;

  const selectAll = document.getElementById("select-all-scenes");
  selectAll.checked =
    state.historyItems.length > 0 &&
    state.historyItems.every((item) => state.selectedIds.has(item.id));
}

async function loadHistory() {
  const params = new URLSearchParams();
  if (state.historyFilterFruit) params.set("fruit", state.historyFilterFruit);
  if (state.historyQuery.trim()) params.set("q", state.historyQuery.trim());
  params.set("limit", "100");

  const data = await fetchJson(`/api/scenes?${params.toString()}`);
  state.historyItems = data.items || [];

  const validIds = new Set(state.historyItems.map((i) => i.id));
  state.selectedIds = new Set([...state.selectedIds].filter((id) => validIds.has(id)));

  const grid = document.getElementById("history-grid");
  const emptyEl = document.getElementById("history-empty");

  if (!state.historyItems.length) {
    grid.innerHTML = "";
    emptyEl.classList.remove("hidden");
    updateSelectedUI();
    return;
  }

  emptyEl.classList.add("hidden");
  grid.innerHTML = state.historyItems
    .map((item) => {
      const checked = state.selectedIds.has(item.id) ? "checked" : "";
      const kcalLabel = item.total_kcal != null ? `${Number(item.total_kcal).toFixed(1)} ккал` : "0 ккал";
      const pills = CLASS_NAMES.filter((c) => (item.counts[c] || 0) > 0)
        .map(
          (c) =>
            `<span class="mini-pill"><span class="class-dot dot-${c}"></span>${c}: ${item.counts[c]}</span>`
        )
        .join("");
      const pillsHtml = pills || '<span class="mini-pill">0 объектов</span>';

      return `
        <article class="scene-card" data-id="${escapeHtml(item.id)}">
          <div class="scene-card-thumb">
            <img src="${escapeHtml(item.image_url)}" alt="${escapeHtml(item.original_filename)}" loading="lazy" />
            <input type="checkbox" class="scene-select-check" data-id="${escapeHtml(item.id)}" ${checked} />
            <span class="scene-kcal-tag">${kcalLabel}</span>
          </div>
          <div class="scene-card-body">
            <div class="scene-date">${escapeHtml(formatDate(item.created_at))}</div>
            <div class="scene-note">${escapeHtml(item.note || item.original_filename)}</div>
            <div class="scene-counts-pills">${pillsHtml}</div>
          </div>
          <div class="scene-card-actions">
            <button type="button" class="btn btn-primary btn-xs btn-open-scene" data-id="${escapeHtml(item.id)}">
              Открыть
            </button>
            <button type="button" class="btn btn-secondary btn-xs btn-csv-scene" data-id="${escapeHtml(item.id)}">
              CSV
            </button>
            <button type="button" class="btn btn-secondary btn-xs btn-json-scene" data-id="${escapeHtml(item.id)}">
              JSON
            </button>
            <button type="button" class="btn btn-danger btn-xs btn-del-scene" data-id="${escapeHtml(item.id)}">
              Удалить
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll(".scene-select-check").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedIds.add(cb.dataset.id);
      else state.selectedIds.delete(cb.dataset.id);
      updateSelectedUI();
    });
  });

  grid.querySelectorAll(".btn-open-scene").forEach((btn) => {
    btn.addEventListener("click", () => openSceneModal(btn.dataset.id));
  });
  grid.querySelectorAll(".btn-csv-scene").forEach((btn) => {
    btn.addEventListener("click", () => triggerExport("csv", [btn.dataset.id]));
  });
  grid.querySelectorAll(".btn-json-scene").forEach((btn) => {
    btn.addEventListener("click", () => triggerExport("json", [btn.dataset.id]));
  });
  grid.querySelectorAll(".btn-del-scene").forEach((btn) => {
    btn.addEventListener("click", () => deleteSceneById(btn.dataset.id));
  });

  updateSelectedUI();
}

function triggerExport(format, ids) {
  const params = new URLSearchParams({ format });
  if (ids && ids.length) params.set("ids", ids.join(","));
  window.location.href = `/api/export?${params.toString()}`;
}

async function deleteSceneById(sceneId) {
  try {
    await fetchJson(`/api/scenes/${encodeURIComponent(sceneId)}`, { method: "DELETE" });
    state.selectedIds.delete(sceneId);
    if (state.activeModalScene && state.activeModalScene.id === sceneId) {
      closeSceneModal();
    }
    showToast("Сцена удалена", "success");
    await Promise.all([loadHealth(), loadHistory()]);
  } catch (err) {
    showToast(err.message || "Не удалось удалить сцену", "error");
  }
}

async function openSceneModal(sceneId) {
  try {
    const detail = await fetchJson(`/api/scenes/${encodeURIComponent(sceneId)}`);
    state.activeModalScene = detail;

    document.getElementById("modal-title").textContent = detail.original_filename;
    document.getElementById("modal-subtitle").textContent =
      `${formatDate(detail.created_at)} · ${detail.image_width}×${detail.image_height} · ${detail.model_name}`;
    document.getElementById("modal-note").textContent = detail.note || "—";
    document.getElementById("modal-total-badge").textContent = `Всего: ${detail.total_count}`;
    document.getElementById("modal-latency-badge").textContent = `${detail.inference_ms.toFixed(1)} мс`;

    const nutBox = document.getElementById("modal-nutrition-box");
    const n = detail.nutrition;
    const itemRows = Object.values(n.items || {})
      .map(
        (it) => `
          <div>
            <strong>${escapeHtml(it.class_name)}</strong> (${it.portion_grams} г):
            ${it.kcal.toFixed(1)} ккал · Б ${it.protein_g.toFixed(2)} · Ж ${it.fat_g.toFixed(2)} · У ${it.carbs_g.toFixed(1)}
          </div>
        `
      )
      .join("");
    nutBox.innerHTML = `
      ${itemRows || "<div>Масса не задана (0 г)</div>"}
      <hr style="border:none;border-top:1px solid #E2E8F0;margin:8px 0;" />
      <div>
        <strong>Итого:</strong> ${n.total_mass_g} г · <strong>${n.total_kcal.toFixed(1)} ккал</strong>
        (Б ${n.total_protein_g.toFixed(2)} г · Ж ${n.total_fat_g.toFixed(2)} г · У ${n.total_carbs_g.toFixed(1)} г)
      </div>
    `;

    document.getElementById("scene-modal").classList.remove("hidden");
    await modalCanvas.load(detail.image_url, detail.detections);
    renderDetectionsList(
      document.getElementById("modal-detections-list"),
      detail.detections,
      modalCanvas
    );
  } catch (err) {
    showToast(err.message || "Не удалось открыть сцену", "error");
  }
}

function closeSceneModal() {
  state.activeModalScene = null;
  document.getElementById("scene-modal").classList.add("hidden");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (tabName === "history") {
    loadHistory().catch((err) => showToast(err.message, "error"));
  } else if (analyzeCanvas && analyzeCanvas.image) {
    analyzeCanvas.render();
  }
}

function initUI() {
  analyzeCanvas = new FruitCanvasRenderer(document.getElementById("analyze-canvas"), (idx) => {
    highlightListRow(document.getElementById("detections-list"), idx);
  });
  modalCanvas = new FruitCanvasRenderer(document.getElementById("modal-canvas"), (idx) => {
    highlightListRow(document.getElementById("modal-detections-list"), idx);
  });

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Layer switching (Analyze + Modal)
  document.querySelectorAll(".layer-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".layer-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      analyzeCanvas.setLayerMode(btn.dataset.layer);
    });
  });
  document.querySelectorAll(".modal-layer-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".modal-layer-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      modalCanvas.setLayerMode(btn.dataset.layer);
    });
  });

  // Upload Dropzone + File Picker
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  document.getElementById("btn-pick-another").addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleAnalyzeFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });
  dropzone.addEventListener("drop", (ev) => {
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleAnalyzeFile(file);
  });

  // Save scene
  document.getElementById("btn-save-scene").addEventListener("click", handleSaveScene);

  // History filters & search
  document.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.historyFilterFruit = pill.dataset.fruit;
      loadHistory().catch((err) => showToast(err.message, "error"));
    });
  });

  let searchTimer = null;
  document.getElementById("history-search").addEventListener("input", (ev) => {
    state.historyQuery = ev.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      loadHistory().catch((err) => showToast(err.message, "error"));
    }, 220);
  });

  document.getElementById("select-all-scenes").addEventListener("change", (ev) => {
    if (ev.target.checked) {
      state.historyItems.forEach((item) => state.selectedIds.add(item.id));
    } else {
      state.selectedIds.clear();
    }
    loadHistory().catch((err) => showToast(err.message, "error"));
  });

  document.getElementById("btn-export-sel-csv").addEventListener("click", () => {
    triggerExport("csv", [...state.selectedIds]);
  });
  document.getElementById("btn-export-sel-json").addEventListener("click", () => {
    triggerExport("json", [...state.selectedIds]);
  });
  document.getElementById("btn-export-all-csv").addEventListener("click", () => {
    triggerExport("csv", null);
  });
  document.getElementById("btn-export-all-json").addEventListener("click", () => {
    triggerExport("json", null);
  });

  // Modal controls
  document.getElementById("btn-modal-close").addEventListener("click", closeSceneModal);
  document.getElementById("scene-modal").addEventListener("click", (ev) => {
    if (ev.target.id === "scene-modal") closeSceneModal();
  });
  document.getElementById("btn-modal-csv").addEventListener("click", () => {
    if (state.activeModalScene) triggerExport("csv", [state.activeModalScene.id]);
  });
  document.getElementById("btn-modal-json").addEventListener("click", () => {
    if (state.activeModalScene) triggerExport("json", [state.activeModalScene.id]);
  });
  document.getElementById("btn-modal-delete").addEventListener("click", () => {
    if (state.activeModalScene) deleteSceneById(state.activeModalScene.id);
  });

  window.addEventListener("resize", () => {
    if (analyzeCanvas && analyzeCanvas.image) analyzeCanvas.render();
    if (modalCanvas && modalCanvas.image && state.activeModalScene) modalCanvas.render();
  });

  loadHealth();
  loadNutritionReference().catch((err) => showToast(err.message, "error"));
}

document.addEventListener("DOMContentLoaded", initUI);
