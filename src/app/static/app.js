"use strict";

const CLASS_NAMES = ["apple", "banana", "pear", "orange"];
const CLASS_LABELS_RU = {
  apple: "Яблоко",
  banana: "Банан",
  pear: "Груша",
  orange: "Апельсин",
};
const CLASS_COLORS = {
  apple: "#EF4444",
  banana: "#EAB308",
  pear: "#22C55E",
  orange: "#F97316",
};

function getClassDisplayName(clsName, russian = true) {
  if (!russian) return clsName;
  return CLASS_LABELS_RU[clsName] || clsName;
}

function fillRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
  ctx.fill();
}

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
  constructor(canvas, onHoverIndexChange, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onHoverIndexChange = onHoverIndexChange || (() => {});
    this.useRussianLabels = Boolean(options.useRussianLabels);
    this.showConfidence = options.showConfidence !== undefined ? Boolean(options.showConfidence) : true;
    this.alwaysShowIndexInLabels = Boolean(options.alwaysShowIndexInLabels);
    this.image = null;
    this.detections = [];
    this.layerMode = "boxes_labels";
    this.highlightedIndex = -1;
    this.highlightedClass = null;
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
    this.highlightedClass = null;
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

  setShowConfidence(show) {
    const next = Boolean(show);
    if (this.showConfidence !== next) {
      this.showConfidence = next;
      this.render();
    }
  }

  setHighlightedIndex(idx) {
    if (this.highlightedIndex !== idx) {
      this.highlightedIndex = idx;
      this.render();
    }
  }

  setHighlightedClass(clsName) {
    if (this.highlightedClass !== clsName) {
      this.highlightedClass = clsName;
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

    const hasIndexFocus = this.highlightedIndex >= 0;
    const hasClassFocus = Boolean(this.highlightedClass);
    const hasFocus = hasIndexFocus || hasClassFocus;
    const classTotals = {};
    this.detections.forEach((d) => {
      classTotals[d.class_name] = (classTotals[d.class_name] || 0) + 1;
    });
    const classRunning = {};
    const showIndexBadges = this.detections.length > 1;

    this.detections.forEach((det, idx) => {
      classRunning[det.class_name] = (classRunning[det.class_name] || 0) + 1;
      const clsOrdinal = classRunning[det.class_name];
      const [rx1, ry1, rx2, ry2] = det.bbox_xyxy;
      const x1 = rx1 * scale;
      const y1 = ry1 * scale;
      const w = (rx2 - rx1) * scale;
      const h = (ry2 - ry1) * scale;
      const color = CLASS_COLORS[det.class_name] || "#2563EB";
      const isFocused = hasIndexFocus
        ? idx === this.highlightedIndex
        : hasClassFocus && det.class_name === this.highlightedClass;

      ctx.save();
      ctx.globalAlpha = hasFocus && !isFocused ? 0.25 : 1.0;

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
        const displayName = getClassDisplayName(det.class_name, this.useRussianLabels);
        const showOrdinal = this.alwaysShowIndexInLabels || showIndexBadges;
        const baseLabel = showOrdinal ? `${displayName} #${clsOrdinal}` : displayName;
        const pct = Math.round(det.confidence * 100);
        const label = this.showConfidence ? `${baseLabel} · ${pct}%` : baseLabel;
        ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        const padX = 8;
        const boxH = 21;
        const textW = ctx.measureText(label).width;
        const pillW = textW + padX * 2;
        const pillX = Math.max(0, Math.min(drawW - pillW, x1));
        const pillY = y1 >= boxH + 4 ? y1 - boxH - 3 : y1 + 3;

        ctx.fillStyle = color;
        fillRoundedRect(ctx, pillX, pillY, pillW, boxH, 6);
        ctx.fillStyle = "#FFFFFF";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pillX + padX, pillY + boxH / 2 + 0.5);
      } else if (this.layerMode === "boxes" && showIndexBadges) {
        const tag = `#${clsOrdinal}`;
        ctx.font = "700 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        const padX = 5;
        const boxH = 17;
        const textW = ctx.measureText(tag).width;
        const pillW = textW + padX * 2;
        const pillX = Math.max(0, Math.min(drawW - pillW, x1));
        const pillY = Math.max(0, y1);
        ctx.fillStyle = color;
        fillRoundedRect(ctx, pillX, pillY, pillW, boxH, 5);
        ctx.fillStyle = "#FFFFFF";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, pillX + padX, pillY + boxH / 2 + 0.5);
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
  detectedCalibers: {},
  manuallyEditedClasses: new Set(),
  caliberScale: 1.0,
  showConfidence: false,
  activeClassFilter: null,
  selectedIds: new Set(),
  historyFilterFruit: "",
  historyQuery: "",
  historySort: "newest",
  historyItems: [],
  activeModalScene: null,
};

function scaleToCaliberKey(scale) {
  if (scale < 0.88) return "small";
  if (scale > 1.12) return "large";
  return "medium";
}

function formatCaliberBadge(caliberKey, count) {
  const plural = Number(count) !== 1;
  if (caliberKey === "small") return plural ? "Мелкие" : "Мелкий";
  if (caliberKey === "large") return plural ? "Крупные" : "Крупный";
  return plural ? "Средние" : "Средний";
}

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
    const badge = document.getElementById("history-count-badge");
    if (badge) {
      badge.textContent = String(h.saved_scenes_count ?? 0);
    }
  } catch {
    /* ignore transient health errors in header */
  }
}

async function loadNutritionReference() {
  state.nutritionRef = await fetchJson("/api/nutrition/reference");
  const tooltipText = `Источник: USDA FoodData Central · База расчёта: ${state.nutritionRef.basis_grams} г`;
  const tooltipEl = document.getElementById("usda-tooltip");
  const infoBtn = document.getElementById("btn-usda-info");
  if (tooltipEl) tooltipEl.textContent = tooltipText;
  if (infoBtn) infoBtn.title = tooltipText;
}

function highlightListRow(listEl, idx, activeClass = null) {
  listEl.querySelectorAll(".detection-row").forEach((el) => {
    const rowIdx = Number(el.dataset.index);
    const rowCls = el.dataset.className;
    const match = idx >= 0 ? rowIdx === idx : Boolean(activeClass && rowCls === activeClass);
    el.classList.toggle("highlighted", match);
  });
}

function renderDetectionsList(listEl, detections, renderer, options = {}) {
  const { russianLabels = false, showConfidence = true, showCoords = true } = options;
  if (!detections.length) {
    listEl.innerHTML = '<li class="detections-empty">Объекты не обнаружены.</li>';
    return;
  }
  const classRunning = {};
  listEl.innerHTML = detections
    .map((det, idx) => {
      classRunning[det.class_name] = (classRunning[det.class_name] || 0) + 1;
      const clsOrd = classRunning[det.class_name];
      const displayName = getClassDisplayName(det.class_name, russianLabels);
      const pct = Math.round(det.confidence * 100);
      const confHtml = showConfidence ? `<span class="detection-conf"> · ${pct}%</span>` : "";
      let coordsHtml = "";
      if (showCoords) {
        const [x1, y1, x2, y2] = det.bbox_xyxy.map((v) => Math.round(v));
        coordsHtml = `<span class="detection-coords">[${x1}, ${y1}, ${x2}, ${y2}]</span>`;
      }
      return `
        <li class="detection-row" data-index="${idx}" data-class-name="${escapeHtml(det.class_name)}">
          <span class="detection-row-left">
            <span class="class-dot dot-${escapeHtml(det.class_name)}"></span>
            <span>#${clsOrd} ${escapeHtml(displayName)}${confHtml}</span>
          </span>
          ${coordsHtml}
        </li>
      `;
    })
    .join("");

  if (listEl.id === "detections-list" && state.activeClassFilter) {
    highlightListRow(listEl, -1, state.activeClassFilter);
  }

  listEl.querySelectorAll(".detection-row").forEach((row) => {
    const idx = Number(row.dataset.index);
    row.addEventListener("mouseenter", () => {
      highlightListRow(listEl, idx, state.activeClassFilter);
      renderer.setHighlightedIndex(idx);
    });
    row.addEventListener("mouseleave", () => {
      const clsFilter = listEl.id === "detections-list" ? state.activeClassFilter : null;
      highlightListRow(listEl, -1, clsFilter);
      renderer.setHighlightedIndex(-1);
    });
    row.addEventListener("click", () => {
      highlightListRow(listEl, idx, state.activeClassFilter);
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
  let totalVitC = 0;
  let totalPotassium = 0;

  for (const cls of CLASS_NAMES) {
    if (!(cls in portionGramsMap)) continue;
    const rawVal = Number(portionGramsMap[cls]);
    const grams = Number.isFinite(rawVal) && rawVal >= 0 ? rawVal : 0;
    const entry = ref.items[cls];
    const factor = grams / ref.basis_grams;
    const vitCPer100 = Number(entry.per_100g.vitamin_c_mg || 0);
    const potassiumPer100 = Number(entry.per_100g.potassium_mg || 0);
    const item = {
      grams,
      kcal: Math.round(entry.per_100g.kcal * factor * 10) / 10,
      protein_g: Math.round(entry.per_100g.protein_g * factor * 100) / 100,
      fat_g: Math.round(entry.per_100g.fat_g * factor * 100) / 100,
      carbs_g: Math.round(entry.per_100g.carbs_g * factor * 10) / 10,
      fiber_g: Math.round(entry.per_100g.fiber_g * factor * 10) / 10,
      vitamin_c_mg: Math.round(vitCPer100 * factor * 10) / 10,
      potassium_mg: Math.round(potassiumPer100 * factor * 10) / 10,
    };
    items[cls] = item;
    totalMass += grams;
    totalKcal += item.kcal;
    totalProtein += item.protein_g;
    totalFat += item.fat_g;
    totalCarbs += item.carbs_g;
    totalFiber += item.fiber_g;
    totalVitC += item.vitamin_c_mg;
    totalPotassium += item.potassium_mg;
  }

  return {
    items,
    total_mass_g: Math.round(totalMass * 100) / 100,
    total_kcal: Math.round(totalKcal * 10) / 10,
    total_protein_g: Math.round(totalProtein * 100) / 100,
    total_fat_g: Math.round(totalFat * 100) / 100,
    total_carbs_g: Math.round(totalCarbs * 10) / 10,
    total_fiber_g: Math.round(totalFiber * 10) / 10,
    total_vitamin_c_mg: Math.round(totalVitC * 10) / 10,
    total_potassium_mg: Math.round(totalPotassium * 10) / 10,
  };
}

function updateClassCaliberTag(cls, grams) {
  const tagEl = document.getElementById(`caliber-tag-${cls}`);
  if (!tagEl || !state.currentAnalyze || !state.nutritionRef) return;
  const count = state.currentAnalyze.counts[cls] || 0;
  if (count <= 0) return;
  const avgGrams = Number(state.nutritionRef.items[cls].average_fruit_grams || 100);
  const ratio = grams / Math.max(1e-6, count * avgGrams);
  const key = scaleToCaliberKey(ratio);
  state.detectedCalibers[cls] = key;
  tagEl.textContent = `· ${formatCaliberBadge(key, count)}`;
}

function updateNutritionTotalsUI() {
  const calc = computeNutritionClient(state.portionGrams);
  if (!calc) return;
  for (const [cls, vals] of Object.entries(calc.items)) {
    const macroEl = document.getElementById(`macros-${cls}`);
    if (macroEl) {
      macroEl.textContent =
        `${Math.round(vals.kcal)} ккал · ` +
        `Б ${vals.protein_g.toFixed(1)} г · ` +
        `Ж ${vals.fat_g.toFixed(1)} г · ` +
        `У ${vals.carbs_g.toFixed(1)} г`;
    }
    const vitEl = document.getElementById(`vitamins-${cls}`);
    if (vitEl) {
      vitEl.innerHTML = `
        <span class="vit-badge">Клетчатка ${vals.fiber_g.toFixed(1)} г</span>
        <span class="vit-badge">Витамин C ${Math.round(vals.vitamin_c_mg)} мг</span>
        <span class="vit-badge">Калий ${Math.round(vals.potassium_mg)} мг</span>
      `;
    }
  }
  const roundedMass = Math.round(calc.total_mass_g * 10) / 10;
  document.getElementById("total-mass-g").textContent = String(roundedMass);
  document.getElementById("total-kcal").textContent = String(Math.round(calc.total_kcal));
  document.getElementById("total-protein-g").textContent = `${calc.total_protein_g.toFixed(1)} г`;
  document.getElementById("total-fat-g").textContent = `${calc.total_fat_g.toFixed(1)} г`;
  document.getElementById("total-carbs-g").textContent = `${calc.total_carbs_g.toFixed(1)} г`;
  document.getElementById("total-fiber-g").textContent = `${calc.total_fiber_g.toFixed(1)} г`;
  const vitcEl = document.getElementById("total-vitc-mg");
  const potEl = document.getElementById("total-potassium-mg");
  if (vitcEl) vitcEl.textContent = `${Math.round(calc.total_vitamin_c_mg)} мг`;
  if (potEl) potEl.textContent = `${Math.round(calc.total_potassium_mg)} мг`;

  // Macro energy balance bar (4 kcal/g P, 9 kcal/g F, 4 kcal/g C)
  const pKcal = calc.total_protein_g * 4;
  const fKcal = calc.total_fat_g * 9;
  const cKcal = calc.total_carbs_g * 4;
  const macroSum = pKcal + fKcal + cKcal;
  let pPct = 0;
  let fPct = 0;
  let cPct = 0;
  if (macroSum > 0) {
    pPct = Math.round((pKcal / macroSum) * 100);
    fPct = Math.round((fKcal / macroSum) * 100);
    cPct = Math.max(0, 100 - pPct - fPct);
  }
  document.getElementById("macro-balance-text").textContent = `Б ${pPct}% · Ж ${fPct}% · У ${cPct}%`;
  document.getElementById("macro-bar-p").style.width = `${pPct}%`;
  document.getElementById("macro-bar-f").style.width = `${fPct}%`;
  document.getElementById("macro-bar-c").style.width = `${cPct}%`;
}

function getSuggestedGrams(cls, count) {
  const ref = state.nutritionRef;
  if (!ref || !ref.items[cls]) return 0;
  return Math.max(0, Math.round(count * Number(ref.items[cls].average_fruit_grams) * state.caliberScale));
}

function setClassMassValue(cls, grams) {
  const clean = Math.max(0, Math.round(Number(grams) * 10) / 10);
  const input = document.getElementById(`mass-input-${cls}`);
  if (input) input.value = String(clean);
  state.portionGrams[cls] = clean;
  updateClassCaliberTag(cls, clean);
}

function recalculateUneditedClasses() {
  if (!state.currentAnalyze || !state.nutritionRef) return;
  const counts = state.currentAnalyze.counts || {};
  CLASS_NAMES.forEach((cls) => {
    const count = counts[cls] || 0;
    if (count > 0 && !state.manuallyEditedClasses.has(cls)) {
      setClassMassValue(cls, getSuggestedGrams(cls, count));
    }
  });
  updateNutritionTotalsUI();
}

function renderNutritionEditor(counts, estimatedPortionGrams = null, estimatedCalibers = null) {
  const container = document.getElementById("nutrition-rows");
  state.portionGrams = {};
  state.detectedCalibers = {};
  state.manuallyEditedClasses = new Set();

  const detectedClasses = CLASS_NAMES.filter((cls) => (counts[cls] || 0) > 0);
  const resetMediumBtn = document.getElementById("btn-reset-medium");
  const copyBtn = document.getElementById("btn-copy-summary");
  resetMediumBtn.disabled = detectedClasses.length === 0;
  copyBtn.disabled = !state.currentAnalyze;

  if (!detectedClasses.length) {
    container.innerHTML =
      '<p class="muted-placeholder">Фрукты не обнаружены — КБЖУ сцены равно 0.</p>';
    updateNutritionTotalsUI();
    return;
  }

  // Highlight segmented caliber button corresponding to dominant/median auto-estimate
  const scaleMap = { small: 0.75, medium: 1, large: 1.25 };
  let activeScale = 1;
  if (estimatedCalibers && detectedClasses.length) {
    const calList = detectedClasses.map((c) => estimatedCalibers[c] || "medium");
    const firstCal = calList[0];
    if (calList.every((c) => c === firstCal) && firstCal in scaleMap) {
      activeScale = scaleMap[firstCal];
    }
  }
  state.caliberScale = activeScale;
  document.querySelectorAll(".caliber-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.scale) === activeScale);
  });

  container.innerHTML = detectedClasses
    .map((cls) => {
      const count = counts[cls];
      const estRaw =
        estimatedPortionGrams && estimatedPortionGrams[cls] != null
          ? Number(estimatedPortionGrams[cls])
          : getSuggestedGrams(cls, count);
      const initialGrams = Math.max(0, Math.round(estRaw));
      const avgGrams = Number(state.nutritionRef.items[cls].average_fruit_grams || 100);
      const estCalKey =
        (estimatedCalibers && estimatedCalibers[cls]) ||
        scaleToCaliberKey(initialGrams / Math.max(1e-6, count * avgGrams));
      state.detectedCalibers[cls] = estCalKey;
      state.portionGrams[cls] = initialGrams;
      const displayName = getClassDisplayName(cls, true);
      const caliberBadgeText = formatCaliberBadge(estCalKey, count);

      return `
        <div class="nutrition-item">
          <div class="ni-head">
            <span class="ni-title">
              <span class="class-dot dot-${cls}"></span>
              <span>${escapeHtml(displayName)}</span>
              <span class="ni-count">· ${count} шт.</span>
              <span class="ni-caliber" id="caliber-tag-${cls}">· ${escapeHtml(caliberBadgeText)}</span>
            </span>
          </div>
          <div class="ni-controls">
            <label class="mass-input-wrap" for="mass-input-${cls}">
              <span class="mass-label">Масса (г)</span>
              <input
                type="number"
                class="mass-input"
                id="mass-input-${cls}"
                data-fruit="${cls}"
                min="0"
                step="1"
                value="${initialGrams}"
              />
            </label>
            <div class="step-btn-group">
              <button type="button" class="btn-step" data-fruit="${cls}" data-delta="-10">−10 г</button>
              <button type="button" class="btn-step" data-fruit="${cls}" data-delta="10">+10 г</button>
            </div>
          </div>
          <div class="ni-macros" id="macros-${cls}"></div>
          <div class="ni-vitamins" id="vitamins-${cls}"></div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".mass-input").forEach((input) => {
    input.addEventListener("input", () => {
      const cls = input.dataset.fruit;
      state.manuallyEditedClasses.add(cls);
      if (input.value.trim() === "") {
        state.portionGrams[cls] = 0;
        updateClassCaliberTag(cls, 0);
        updateNutritionTotalsUI();
        return;
      }
      let val = Number(input.value);
      if (!Number.isFinite(val) || val < 0) {
        val = 0;
        input.value = "0";
      }
      state.portionGrams[cls] = val;
      updateClassCaliberTag(cls, val);
      updateNutritionTotalsUI();
    });
    input.addEventListener("blur", () => {
      const cls = input.dataset.fruit;
      if (input.value.trim() === "") {
        input.value = "0";
        state.portionGrams[cls] = 0;
        updateClassCaliberTag(cls, 0);
        updateNutritionTotalsUI();
      }
    });
  });

  container.querySelectorAll(".btn-step").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cls = btn.dataset.fruit;
      const delta = Number(btn.dataset.delta);
      const current = Number(state.portionGrams[cls] || 0);
      state.manuallyEditedClasses.add(cls);
      setClassMassValue(cls, Math.max(0, current + delta));
      updateNutritionTotalsUI();
    });
  });

  updateNutritionTotalsUI();
}

function applyClassFilter(clsName) {
  if (!state.currentAnalyze) return;
  const next = state.activeClassFilter === clsName ? null : clsName;
  state.activeClassFilter = next;

  document.querySelectorAll(".fruit-counter-card").forEach((card) => {
    const isActive = card.dataset.fruit === next;
    card.classList.toggle("active", isActive);
    card.setAttribute("aria-pressed", String(isActive));
  });

  const filterBar = document.getElementById("class-filter-bar");
  const filterNameEl = document.getElementById("class-filter-name");
  if (next) {
    filterNameEl.textContent = getClassDisplayName(next, true);
    filterBar.classList.remove("hidden");
  } else {
    filterBar.classList.add("hidden");
  }

  analyzeCanvas.setHighlightedClass(next);
  highlightListRow(document.getElementById("detections-list"), -1, next);
}

async function copyNutritionSummary() {
  if (!state.currentAnalyze || !state.nutritionRef) return;
  const calc = computeNutritionClient(state.portionGrams);
  const counts = state.currentAnalyze.counts || {};
  const fruitsText = CLASS_NAMES.filter((c) => (counts[c] || 0) > 0)
    .map((c) => `${getClassDisplayName(c, true)}: ${counts[c]} шт. (${state.portionGrams[c] || 0} г)`)
    .join(", ");

  const lines = [
    `FruitLens — Сводка анализа (${state.currentAnalyze.original_filename})`,
    `Объекты (${state.currentAnalyze.total_count}): ${fruitsText || "не обнаружены"}`,
    `Итого: ${calc.total_mass_g} г | ${calc.total_kcal.toFixed(1)} ккал | Б: ${calc.total_protein_g.toFixed(1)} г | Ж: ${calc.total_fat_g.toFixed(1)} г | У: ${calc.total_carbs_g.toFixed(1)} г | Клетчатка: ${calc.total_fiber_g.toFixed(1)} г | Витамин C: ${Math.round(calc.total_vitamin_c_mg)} мг | Калий: ${Math.round(calc.total_potassium_mg)} мг`,
    `Источник: ${state.nutritionRef.source} (база: на ${state.nutritionRef.basis_grams} г)`,
  ];
  const text = lines.join("\n");

  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showToast("Сводка КБЖУ скопирована в буфер обмена", "success");
  } catch {
    showToast("Не удалось скопировать сводку", "error");
  }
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
    if (!state.nutritionRef) {
      await loadNutritionReference();
    }

    const formData = new FormData();
    formData.append("file", file);
    const data = await fetchJson("/api/analyze", { method: "POST", body: formData });
    state.currentAnalyze = data;
    state.activeClassFilter = null;
    document.querySelectorAll(".fruit-counter-card").forEach((card) => {
      card.classList.remove("active");
      card.setAttribute("aria-pressed", "false");
    });
    document.getElementById("class-filter-bar").classList.add("hidden");

    analyzeCanvas.setShowConfidence(state.showConfidence);
    await analyzeCanvas.load(data.preview_url, data.detections);

    document.getElementById("image-meta-bar").classList.remove("hidden");
    document.getElementById("meta-filename").textContent = data.original_filename;

    CLASS_NAMES.forEach((cls) => {
      document.getElementById(`count-${cls}`).textContent = String(data.counts[cls] || 0);
    });
    document.getElementById("badge-total-count").textContent = `Всего: ${data.total_count}`;
    document.getElementById("detections-summary-count").textContent = String(data.detections.length);

    document
      .getElementById("empty-scene-banner")
      .classList.toggle("hidden", data.total_count > 0);

    renderDetectionsList(
      document.getElementById("detections-list"),
      data.detections,
      analyzeCanvas,
      { russianLabels: true, showConfidence: state.showConfidence, showCoords: false }
    );
    renderNutritionEditor(
      data.counts,
      data.estimated_portion_grams || null,
      data.estimated_calibers || null
    );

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

function collectCurrentPortionGrams() {
  const result = {};
  if (!state.currentAnalyze) return result;
  const counts = state.currentAnalyze.counts || {};
  CLASS_NAMES.forEach((cls) => {
    const input = document.getElementById(`mass-input-${cls}`);
    if (input) {
      const raw = Number(input.value);
      const val = Number.isFinite(raw) && raw >= 0 ? Math.round(raw * 100) / 100 : 0;
      result[cls] = val;
      state.portionGrams[cls] = val;
    } else if ((counts[cls] || 0) > 0) {
      const fallback = Number(state.portionGrams[cls] ?? getSuggestedGrams(cls, counts[cls]));
      result[cls] = Number.isFinite(fallback) && fallback >= 0 ? fallback : 0;
    }
  });
  return result;
}

async function handleSaveScene() {
  if (!state.currentAnalyze) return;
  const saveBtn = document.getElementById("btn-save-scene");
  const noteInput = document.getElementById("scene-note");
  saveBtn.disabled = true;

  try {
    const portionPayload = collectCurrentPortionGrams();
    const saved = await fetchJson("/api/scenes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_id: state.currentAnalyze.upload_id,
        note: noteInput.value.trim(),
        portion_grams: portionPayload,
      }),
    });
    noteInput.value = "";
    state.currentAnalyze = null;
    showToast(`Сцена сохранена в дневник (${Math.round(saved.total_kcal || 0)} ккал)`, "success");
    await Promise.all([loadHealth(), loadTodayDiary(), loadHistory()]);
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

function sortHistoryItems(items, sortMode) {
  const copy = [...items];
  if (sortMode === "oldest") {
    copy.sort((a, b) => String(a.created_at).localeCompare(String(b.created_at)));
  } else if (sortMode === "most_objects") {
    copy.sort(
      (a, b) =>
        (b.total_count || 0) - (a.total_count || 0) ||
        String(b.created_at).localeCompare(String(a.created_at))
    );
  } else if (sortMode === "most_kcal") {
    copy.sort(
      (a, b) =>
        (Number(b.total_kcal) || 0) - (Number(a.total_kcal) || 0) ||
        String(b.created_at).localeCompare(String(a.created_at))
    );
  } else {
    copy.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
  }
  return copy;
}

function formatDiaryNumber(val, decimals = 0) {
  const n = Number(val) || 0;
  if (decimals === 0) return String(Math.round(n));
  const rounded = Math.round(n * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

function updateDiaryMetricUI(prefix, metric, unit, decimals = 0) {
  const valEl = document.getElementById(`diary-${prefix}-value`);
  const badgeEl = document.getElementById(`diary-${prefix}-badge`);
  const barEl = document.getElementById(`diary-${prefix}-bar`);
  if (!valEl || !barEl) return;

  const currentStr = formatDiaryNumber(metric.current, decimals);
  const targetStr = formatDiaryNumber(metric.target, 0);
  const pct = Math.max(0, Number(metric.percent) || 0);
  const achieved = Boolean(metric.achieved);

  valEl.textContent = `${currentStr} / ${targetStr} ${unit} (${pct}%)`;
  barEl.style.width = `${Math.min(100, pct)}%`;
  barEl.classList.toggle("achieved", achieved);
  if (badgeEl) {
    badgeEl.classList.toggle("hidden", !achieved);
  }
}

async function loadTodayDiary() {
  try {
    const tzOffsetMinutes = -new Date().getTimezoneOffset();
    const diary = await fetchJson(
      `/api/diary/today?tz_offset_minutes=${encodeURIComponent(tzOffsetMinutes)}`
    );
    const metaEl = document.getElementById("diary-today-meta");
    const mealsEl = document.getElementById("diary-meals-pill");
    const recEl = document.getElementById("diary-recommendation");

    if (metaEl) {
      const formattedDate = formatDate(`${diary.date}T12:00:00`).split(",")[0];
      metaEl.textContent = `${formattedDate} · Масса порций за день: ${formatDiaryNumber(diary.total_mass_g, 0)} г`;
    }
    if (mealsEl) {
      mealsEl.textContent = `Приёмов пищи: ${diary.scenes_count}`;
    }
    updateDiaryMetricUI("kcal", diary.kcal, "ккал", 0);
    updateDiaryMetricUI("vitc", diary.vitamin_c_mg, "мг", 0);
    updateDiaryMetricUI("potassium", diary.potassium_mg, "мг", 0);
    updateDiaryMetricUI("fiber", diary.fiber_g, "г", 1);

    if (recEl) {
      recEl.textContent = diary.recommendation;
    }
  } catch {
    /* keep UI resilient if diary endpoint fails transiently */
  }
}

function renderHistoryGrid() {
  const sorted = sortHistoryItems(state.historyItems, state.historySort);
  const grid = document.getElementById("history-grid");
  const emptyEl = document.getElementById("history-empty");

  const sumFruits = sorted.reduce((acc, it) => acc + (Number(it.total_count) || 0), 0);
  const sumKcal = sorted.reduce((acc, it) => acc + (Number(it.total_kcal) || 0), 0);
  document.getElementById("hist-sum-scenes").textContent = String(sorted.length);
  document.getElementById("hist-sum-fruits").textContent = String(sumFruits);
  document.getElementById("hist-sum-kcal").textContent = String(Math.round(sumKcal));

  if (!sorted.length) {
    grid.innerHTML = "";
    emptyEl.classList.remove("hidden");
    updateSelectedUI();
    return;
  }

  emptyEl.classList.add("hidden");
  grid.innerHTML = sorted
    .map((item) => {
      const checked = state.selectedIds.has(item.id) ? "checked" : "";
      const kcalVal = Math.round(Number(item.total_kcal) || 0);
      const kcalLabel = `${kcalVal} ккал`;
      const massVal = Math.round(Number(item.total_mass_g) || 0);
      const massHtml = `<span class="scene-mass-meta">Порция: ${massVal} г</span>`;
      const pills = CLASS_NAMES.filter((c) => (item.counts[c] || 0) > 0)
        .map(
          (c) =>
            `<span class="mini-pill"><span class="class-dot dot-${c}"></span>${getClassDisplayName(c, true)}: ${item.counts[c]}</span>`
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
            <div class="scene-card-top-meta">
              <span class="scene-date">${escapeHtml(formatDate(item.created_at))}</span>
              ${massHtml}
            </div>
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

async function loadHistory() {
  const params = new URLSearchParams();
  if (state.historyFilterFruit) params.set("fruit", state.historyFilterFruit);
  if (state.historyQuery.trim()) params.set("q", state.historyQuery.trim());
  params.set("limit", "100");

  const data = await fetchJson(`/api/scenes?${params.toString()}`);
  state.historyItems = data.items || [];

  const validIds = new Set(state.historyItems.map((i) => i.id));
  state.selectedIds = new Set([...state.selectedIds].filter((id) => validIds.has(id)));
  renderHistoryGrid();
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
    await Promise.all([loadHealth(), loadTodayDiary(), loadHistory()]);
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
            <strong>${escapeHtml(getClassDisplayName(it.class_name, true))}</strong> (${it.portion_grams} г):
            ${Math.round(it.kcal)} ккал · Б ${Number(it.protein_g).toFixed(1)} · Ж ${Number(it.fat_g).toFixed(1)} · У ${Number(it.carbs_g).toFixed(1)} · C ${Math.round(Number(it.vitamin_c_mg || 0))} мг · K ${Math.round(Number(it.potassium_mg || 0))} мг
          </div>
        `
      )
      .join("");
    nutBox.innerHTML = `
      ${itemRows || "<div>Масса не задана (0 г)</div>"}
      <hr style="border:none;border-top:1px solid #E2E8F0;margin:8px 0;" />
      <div>
        <strong>Итого:</strong> ${n.total_mass_g} г · <strong>${Math.round(n.total_kcal)} ккал</strong>
        (Б ${Number(n.total_protein_g).toFixed(1)} г · Ж ${Number(n.total_fat_g).toFixed(1)} г · У ${Number(n.total_carbs_g).toFixed(1)} г · Клетч. ${Number(n.total_fiber_g || 0).toFixed(1)} г · C ${Math.round(Number(n.total_vitamin_c_mg || 0))} мг · K ${Math.round(Number(n.total_potassium_mg || 0))} мг)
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
    loadTodayDiary();
    loadHistory().catch((err) => showToast(err.message, "error"));
  } else if (analyzeCanvas && analyzeCanvas.image) {
    analyzeCanvas.render();
  }
}

function initUI() {
  analyzeCanvas = new FruitCanvasRenderer(
    document.getElementById("analyze-canvas"),
    (idx) => {
      highlightListRow(document.getElementById("detections-list"), idx, state.activeClassFilter);
    },
    { useRussianLabels: true, showConfidence: state.showConfidence, alwaysShowIndexInLabels: true }
  );
  modalCanvas = new FruitCanvasRenderer(
    document.getElementById("modal-canvas"),
    (idx) => {
      highlightListRow(document.getElementById("modal-detections-list"), idx);
    },
    { useRussianLabels: false, showConfidence: true, alwaysShowIndexInLabels: false }
  );

  // Confidence toggle (default OFF)
  const confToggle = document.getElementById("toggle-confidence");
  if (confToggle) {
    confToggle.checked = state.showConfidence;
    confToggle.addEventListener("change", () => {
      state.showConfidence = Boolean(confToggle.checked);
      analyzeCanvas.setShowConfidence(state.showConfidence);
      if (state.currentAnalyze) {
        renderDetectionsList(
          document.getElementById("detections-list"),
          state.currentAnalyze.detections,
          analyzeCanvas,
          { russianLabels: true, showConfidence: state.showConfidence, showCoords: false }
        );
      }
    });
  }

  // Accessible click-toggle for USDA tooltip
  const infoWrap = document.querySelector(".info-tooltip-wrap");
  const infoBtn = document.getElementById("btn-usda-info");
  if (infoWrap && infoBtn) {
    infoBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      infoWrap.classList.toggle("open");
    });
    document.addEventListener("click", (ev) => {
      if (!infoWrap.contains(ev.target)) {
        infoWrap.classList.remove("open");
      }
    });
  }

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

  // Save scene & quick KBJU controls
  document.getElementById("btn-save-scene").addEventListener("click", handleSaveScene);

  document.querySelectorAll(".fruit-counter-card").forEach((card) => {
    card.addEventListener("click", () => applyClassFilter(card.dataset.fruit));
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        applyClassFilter(card.dataset.fruit);
      }
    });
  });
  document.getElementById("btn-clear-class-filter").addEventListener("click", () => {
    if (state.activeClassFilter) applyClassFilter(state.activeClassFilter);
  });

  document.querySelectorAll(".caliber-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".caliber-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.caliberScale = Number(btn.dataset.scale) || 1.0;
      recalculateUneditedClasses();
    });
  });

  document.getElementById("btn-reset-medium").addEventListener("click", () => {
    state.manuallyEditedClasses.clear();
    state.caliberScale = 1.0;
    document.querySelectorAll(".caliber-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.scale) === 1);
    });
    if (!state.currentAnalyze || !state.nutritionRef) return;
    const counts = state.currentAnalyze.counts || {};
    CLASS_NAMES.forEach((cls) => {
      const count = counts[cls] || 0;
      if (count > 0) {
        setClassMassValue(cls, getSuggestedGrams(cls, count));
      }
    });
    updateNutritionTotalsUI();
  });

  document.getElementById("btn-copy-summary").addEventListener("click", copyNutritionSummary);

  // History filters, sort & search
  document.getElementById("history-sort").addEventListener("change", (ev) => {
    state.historySort = ev.target.value;
    renderHistoryGrid();
  });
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

  document.addEventListener("keydown", (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const tag = ev.target && ev.target.tagName ? ev.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (ev.target && ev.target.isContentEditable)) {
      if (ev.key === "Escape" && !document.getElementById("scene-modal").classList.contains("hidden")) {
        closeSceneModal();
      }
      return;
    }

    const modalOpen = !document.getElementById("scene-modal").classList.contains("hidden");
    if (ev.key === "Escape" && modalOpen) {
      closeSceneModal();
      return;
    }

    const layerMap = { "1": "boxes_labels", "2": "boxes", "3": "original" };
    const layer = layerMap[ev.key];
    if (!layer) return;

    if (modalOpen) {
      const btn = document.querySelector(`.modal-layer-btn[data-layer="${layer}"]`);
      if (btn) btn.click();
    } else if (document.getElementById("tab-analyze").classList.contains("active")) {
      const btn = document.querySelector(`.layer-btn[data-layer="${layer}"]`);
      if (btn) btn.click();
    }
  });

  loadHealth();
  loadTodayDiary();
  loadNutritionReference().catch((err) => showToast(err.message, "error"));
}

document.addEventListener("DOMContentLoaded", initUI);
