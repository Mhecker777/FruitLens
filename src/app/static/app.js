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
    this.gtBoxes = [];
    this.showGtBoxes = true;
    this.layerMode = "boxes_labels";
    this.highlightedIndex = -1;
    this.highlightedClass = null;
    this.overlayZones = [];
    this.misplacedDetections = {};
    this.highlightedZoneId = null;
    this.zoneDrawEnabled = false;
    this.onZoneDrawn = null;
    this.dragStart = null;
    this.dragCurrent = null;
    this.drawW = 0;
    this.drawH = 0;
    this.scale = 1;
    this.offsetX = 0;
    this.offsetY = 0;

    this.canvas.addEventListener("mousedown", (ev) => this._handleMouseDown(ev));
    this.canvas.addEventListener("mousemove", (ev) => {
      if (!this.dragStart) this._handlePointerMove(ev);
    });
    this.canvas.addEventListener("mouseleave", () => {
      if (!this.dragStart && this.highlightedIndex !== -1) {
        this.highlightedIndex = -1;
        this.render();
        this.onHoverIndexChange(-1);
      }
    });
    window.addEventListener("mousemove", (ev) => this._handleDragMove(ev));
    window.addEventListener("mouseup", (ev) => this._handleDragEnd(ev));
  }

  load(imageUrl, detections, gtBoxes = []) {
    this.detections = detections || [];
    this.gtBoxes = Array.isArray(gtBoxes) ? gtBoxes : [];
    this.highlightedIndex = -1;
    this.highlightedClass = null;
    this.dragStart = null;
    this.dragCurrent = null;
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

  setShowGtBoxes(show) {
    const next = Boolean(show);
    if (this.showGtBoxes !== next) {
      this.showGtBoxes = next;
      this.render();
    }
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

  setOverlayZones(zones, misplacedMap = {}) {
    this.overlayZones = Array.isArray(zones) ? zones : [];
    this.misplacedDetections = misplacedMap && typeof misplacedMap === "object" ? misplacedMap : {};
    this.render();
  }

  setHighlightedZoneId(zoneId) {
    const next = zoneId || null;
    if (this.highlightedZoneId !== next) {
      this.highlightedZoneId = next;
      this.render();
    }
  }

  setZoneDrawMode(enabled, onZoneDrawn = null) {
    this.zoneDrawEnabled = Boolean(enabled);
    this.onZoneDrawn = typeof onZoneDrawn === "function" ? onZoneDrawn : null;
    this.dragStart = null;
    this.dragCurrent = null;
    this.canvas.classList.toggle("drawing-zone", this.zoneDrawEnabled);
    if (this.zoneDrawEnabled && this.highlightedIndex !== -1) {
      this.highlightedIndex = -1;
      this.onHoverIndexChange(-1);
    }
    this.render();
  }

  _getNormalizedPoint(ev) {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    return {
      rx: Math.max(0, Math.min(1, (ev.clientX - rect.left) / w)),
      ry: Math.max(0, Math.min(1, (ev.clientY - rect.top) / h)),
    };
  }

  _handleMouseDown(ev) {
    if (!this.zoneDrawEnabled || !this.image || ev.button !== 0) return;
    ev.preventDefault();
    const pt = this._getNormalizedPoint(ev);
    this.dragStart = pt;
    this.dragCurrent = pt;
    this.render();
  }

  _handleDragMove(ev) {
    if (!this.dragStart) return;
    this.dragCurrent = this._getNormalizedPoint(ev);
    this.render();
  }

  _handleDragEnd(ev) {
    if (!this.dragStart) return;
    const endPt = this._getNormalizedPoint(ev);
    const startPt = this.dragStart;
    this.dragStart = null;
    this.dragCurrent = null;

    const rx1 = Math.min(startPt.rx, endPt.rx);
    const ry1 = Math.min(startPt.ry, endPt.ry);
    const rx2 = Math.max(startPt.rx, endPt.rx);
    const ry2 = Math.max(startPt.ry, endPt.ry);

    const pxW = (rx2 - rx1) * Math.max(1, this.drawW);
    const pxH = (ry2 - ry1) * Math.max(1, this.drawH);
    this.render();

    if (pxW < 18 || pxH < 18) {
      showToast("Потяните курсором по фото, чтобы задать размер полки", "info");
      return;
    }
    if (this.onZoneDrawn) {
      this.onZoneDrawn({ rx1, ry1, rx2, ry2 });
    }
  }

  _handlePointerMove(ev) {
    if (!this.image || this.layerMode === "original" || !this.detections.length || this.zoneDrawEnabled) {
      return;
    }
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
    this.drawW = drawW;
    this.drawH = drawH;
    this.offsetX = 0;
    this.offsetY = 0;

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, drawW, drawH);
    ctx.drawImage(this.image, 0, 0, drawW, drawH);

    if (this.layerMode === "original") return;

    const getZoneColor = (zone) => {
      if (zone.misplacedCount > 0 && zone.status === "ok") return "#F59E0B";
      if (zone.status === "ok") return "#22C55E";
      if (zone.status === "warn") return "#F59E0B";
      return "#EF4444";
    };

    if (this.overlayZones.length) {
      this.overlayZones.forEach((zone) => {
        const zx1 = zone.rx1 * drawW;
        const zy1 = zone.ry1 * drawH;
        const zw = (zone.rx2 - zone.rx1) * drawW;
        const zh = (zone.ry2 - zone.ry1) * drawH;
        const zoneColor = getZoneColor(zone);
        const isZoneHighlighted = this.highlightedZoneId && zone.id === this.highlightedZoneId;

        ctx.save();
        if (isZoneHighlighted) {
          ctx.fillStyle = `${zoneColor}22`;
          ctx.fillRect(zx1 + 2, zy1 + 2, Math.max(1, zw - 4), Math.max(1, zh - 4));
        }
        ctx.strokeStyle = zoneColor;
        ctx.lineWidth = isZoneHighlighted ? 3.2 : 2;
        ctx.setLineDash(isZoneHighlighted ? [] : [7, 5]);
        ctx.strokeRect(zx1 + 2, zy1 + 2, Math.max(1, zw - 4), Math.max(1, zh - 4));
        ctx.setLineDash([]);
        ctx.restore();
      });
    }

    if (this.detections.length) {
      const hasIndexFocus = this.highlightedIndex >= 0;
      const hasClassFocus = Boolean(this.highlightedClass);
      const hasFocus = hasIndexFocus || hasClassFocus;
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
        const misplacedInfo =
          this.overlayZones.length > 0 ? this.misplacedDetections[idx] || null : null;

        ctx.save();
        ctx.globalAlpha = hasFocus && !isFocused ? 0.25 : 1.0;

        if (misplacedInfo) {
          ctx.fillStyle = "rgba(239, 68, 68, 0.16)";
          ctx.fillRect(x1, y1, w, h);
          ctx.lineWidth = 2.6;
          ctx.strokeStyle = "#EF4444";
          ctx.setLineDash([5, 3]);
          ctx.strokeRect(
            Math.max(1, x1 - 3),
            Math.max(1, y1 - 3),
            Math.max(2, w + 6),
            Math.max(2, h + 6)
          );
          ctx.setLineDash([]);
        }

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

        if (misplacedInfo) {
          const expectedRu = getClassDisplayName(misplacedInfo.expectedClass, true);
          const misLabel = `⚠ Не там (нужно: ${expectedRu})`;
          ctx.font = "700 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
          const padX = 6;
          const boxH = 19;
          const textW = ctx.measureText(misLabel).width;
          const pillW = textW + padX * 2;
          const pillX = Math.max(0, Math.min(drawW - pillW, x1));
          const pillY = y1 + h + boxH + 4 <= drawH ? y1 + h + 3 : Math.max(0, y1 + h - boxH - 3);

          ctx.fillStyle = "#DC2626";
          fillRoundedRect(ctx, pillX, pillY, pillW, boxH, 5);
          ctx.fillStyle = "#FFFFFF";
          ctx.textBaseline = "middle";
          ctx.fillText(misLabel, pillX + padX, pillY + boxH / 2 + 0.5);
        }

        ctx.restore();
      });
    }

    if (this.overlayZones.length) {
      this.overlayZones.forEach((zone) => {
        const zx1 = zone.rx1 * drawW;
        const zy1 = zone.ry1 * drawH;
        const zoneColor = getZoneColor(zone);
        const targetTag =
          zone.targetClass && zone.targetClass !== "any"
            ? ` [${getClassDisplayName(zone.targetClass, true)}]`
            : "";
        const misTag = zone.misplacedCount > 0 ? ` · ⚠ ${zone.misplacedCount} не там` : "";
        const zLabel = `${zone.name}${targetTag} · ${zone.count}/${zone.norm} (${zone.pct}%)${misTag}`;

        ctx.save();
        ctx.font = "700 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        const tw = ctx.measureText(zLabel).width;
        const pillW = tw + 16;
        const pillH = 22;
        const px = Math.max(4, Math.min(drawW - pillW - 4, zx1 + 8));
        const py = Math.max(4, Math.min(drawH - pillH - 4, zy1 + 8));

        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        fillRoundedRect(ctx, px, py, pillW, pillH, 6);
        ctx.fillStyle = zoneColor;
        fillRoundedRect(ctx, px, py, 5, pillH, 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.textBaseline = "middle";
        ctx.fillText(zLabel, px + 10, py + pillH / 2 + 0.5);
        ctx.restore();
      });
    }

    if (this.dragStart && this.dragCurrent) {
      const rx1 = Math.min(this.dragStart.rx, this.dragCurrent.rx) * drawW;
      const ry1 = Math.min(this.dragStart.ry, this.dragCurrent.ry) * drawH;
      const rx2 = Math.max(this.dragStart.rx, this.dragCurrent.rx) * drawW;
      const ry2 = Math.max(this.dragStart.ry, this.dragCurrent.ry) * drawH;
      const rw = Math.max(1, rx2 - rx1);
      const rh = Math.max(1, ry2 - ry1);

      ctx.save();
      ctx.fillStyle = "rgba(37, 99, 235, 0.16)";
      ctx.fillRect(rx1, ry1, rw, rh);
      ctx.strokeStyle = "#2563EB";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(rx1, ry1, rw, rh);
      ctx.setLineDash([]);

      const hint = "Новая полка";
      ctx.font = "700 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      const pillW = ctx.measureText(hint).width + 14;
      const pillX = Math.max(4, Math.min(drawW - pillW - 4, rx1 + 6));
      const pillY = Math.max(4, Math.min(drawH - 24, ry1 + 6));
      ctx.fillStyle = "#2563EB";
      fillRoundedRect(ctx, pillX, pillY, pillW, 20, 5);
      ctx.fillStyle = "#FFFFFF";
      ctx.textBaseline = "middle";
      ctx.fillText(hint, pillX + 7, pillY + 10.5);
      ctx.restore();
    }

    if (this.showGtBoxes && this.gtBoxes.length) {
      this.gtBoxes.forEach((gb) => {
        const [gx1, gy1, gx2, gy2] = gb.bbox_xyxy;
        const x1 = gx1 * scale;
        const y1 = gy1 * scale;
        const w = (gx2 - gx1) * scale;
        const h = (gy2 - gy1) * scale;

        ctx.save();
        ctx.strokeStyle = "#10B981";
        ctx.lineWidth = 2.2;
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(x1, y1, w, h);
        ctx.setLineDash([]);

        if (this.layerMode === "boxes_labels") {
          const gtName = getClassDisplayName(gb.class_name, this.useRussianLabels);
          const gtLabel = `GT: ${gtName}`;
          ctx.font = "700 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
          const tw = ctx.measureText(gtLabel).width;
          const pillW = tw + 12;
          const pillH = 18;
          const px = Math.max(0, Math.min(drawW - pillW, x1));
          const py = y1 + h + pillH + 3 <= drawH ? y1 + h + 2 : Math.max(0, y1 + h - pillH - 2);
          ctx.fillStyle = "rgba(16, 185, 129, 0.92)";
          fillRoundedRect(ctx, px, py, pillW, pillH, 5);
          ctx.fillStyle = "#FFFFFF";
          ctx.textBaseline = "middle";
          ctx.fillText(gtLabel, px + 6, py + pillH / 2 + 0.5);
        }
        ctx.restore();
      });
    }
  }
}

/* Application State */
const state = {
  nutritionRef: null,
  currentAnalyze: null,
  productMode: "diary",
  retailLayout: "2_rows",
  retailNorm: 10,
  retailZoneSpecs: [],
  retailZones: [],
  retailMisplaced: {},
  isDrawingRetailZone: false,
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
  debugMode: "batch",
  debugQueuedFiles: [],
  debugResult: null,
  debugFilter: "all",
  debugSelectedIdx: 0,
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
let debugCanvas = null;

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
    const debugConf = document.getElementById("debug-conf-input");
    if (debugConf && h.conf_threshold !== undefined) {
      debugConf.value = String(Number(h.conf_threshold).toFixed(2));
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
  const visibleEl = document.getElementById("usda-source-visible");
  if (tooltipEl) tooltipEl.textContent = tooltipText;
  if (infoBtn) infoBtn.title = tooltipText;
  if (visibleEl) {
    visibleEl.textContent =
      `Источник: ${state.nutritionRef.source} · База расчёта: на ${state.nutritionRef.basis_grams} г · ` +
      "Массу порции (г) можно ввести или скорректировать вручную";
  }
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

async function copyTextToClipboard(text, successMsg, errorMsg) {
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
    showToast(successMsg, "success");
  } catch {
    showToast(errorMsg, "error");
  }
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
  await copyTextToClipboard(
    lines.join("\n"),
    "Сводка КБЖУ скопирована в буфер обмена",
    "Не удалось скопировать сводку"
  );
}

const RETAIL_STORAGE_KEY = "fruitlens.retailShelfConfig.v1";
let _customZoneSeq = 1;

function nextCustomZoneId() {
  _customZoneSeq += 1;
  return `cz_${Date.now().toString(36)}_${_customZoneSeq}`;
}

function saveRetailConfig() {
  try {
    if (typeof localStorage === "undefined") return;
    const payload = {
      layout: state.retailLayout,
      norm: state.retailNorm,
      zoneSpecs: state.retailZoneSpecs.map((z) => ({
        id: String(z.id || nextCustomZoneId()),
        name: String(z.name || "Полка"),
        rx1: Number(z.rx1),
        ry1: Number(z.ry1),
        rx2: Number(z.rx2),
        ry2: Number(z.ry2),
        targetClass: CLASS_NAMES.includes(z.targetClass) ? z.targetClass : "any",
        norm: Math.max(1, Math.round(Number(z.norm) || state.retailNorm || 10)),
      })),
    };
    localStorage.setItem(RETAIL_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    /* ignore storage quota or privacy restrictions */
  }
}

function loadRetailConfig() {
  const validLayouts = new Set(["2_rows", "3_rows", "grid_2x2", "full", "custom"]);
  try {
    if (typeof localStorage === "undefined") {
      return getRetailZoneTemplates(state.retailLayout, state.retailNorm);
    }
    const raw = localStorage.getItem(RETAIL_STORAGE_KEY);
    if (!raw) {
      return getRetailZoneTemplates(state.retailLayout, state.retailNorm);
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") {
      return getRetailZoneTemplates(state.retailLayout, state.retailNorm);
    }
    if (validLayouts.has(parsed.layout)) {
      state.retailLayout = parsed.layout;
    }
    const parsedNorm = Math.round(Number(parsed.norm));
    if (Number.isFinite(parsedNorm) && parsedNorm >= 1 && parsedNorm <= 500) {
      state.retailNorm = parsedNorm;
    }
    if (Array.isArray(parsed.zoneSpecs)) {
      const cleaned = parsed.zoneSpecs
        .filter((z) => z && typeof z === "object")
        .map((z, i) => {
          const rx1 = Math.max(0, Math.min(1, Number(z.rx1)));
          const ry1 = Math.max(0, Math.min(1, Number(z.ry1)));
          const rx2 = Math.max(0, Math.min(1, Number(z.rx2)));
          const ry2 = Math.max(0, Math.min(1, Number(z.ry2)));
          if (
            !Number.isFinite(rx1) ||
            !Number.isFinite(ry1) ||
            !Number.isFinite(rx2) ||
            !Number.isFinite(ry2) ||
            rx2 <= rx1 ||
            ry2 <= ry1
          ) {
            return null;
          }
          const zNorm = Math.round(Number(z.norm));
          return {
            id: typeof z.id === "string" && z.id ? z.id : `restored_${i + 1}`,
            name: typeof z.name === "string" && z.name.trim() ? z.name.trim().slice(0, 40) : `Полка ${i + 1}`,
            rx1,
            ry1,
            rx2,
            ry2,
            targetClass: CLASS_NAMES.includes(z.targetClass) ? z.targetClass : "any",
            norm: Number.isFinite(zNorm) && zNorm >= 1 && zNorm <= 500 ? zNorm : state.retailNorm,
          };
        })
        .filter(Boolean);
      if (cleaned.length > 0 || state.retailLayout === "custom") {
        return cleaned;
      }
    }
  } catch {
    /* fallback to defaults */
  }
  return getRetailZoneTemplates(state.retailLayout, state.retailNorm);
}

function downloadCanvasSnapshot() {
  const canvas = document.getElementById("analyze-canvas");
  if (!canvas || !analyzeCanvas || !analyzeCanvas.image) return;
  try {
    const rawName = state.currentAnalyze ? state.currentAnalyze.original_filename : "scene.jpg";
    const stem = rawName.replace(/\.[^.]+$/, "") || "scene";
    const link = document.createElement("a");
    link.href = canvas.toDataURL("image/png");
    link.download = `${stem}_fruitlens.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    showToast("Разметка сохранена в PNG", "success");
  } catch {
    showToast("Не удалось сохранить PNG", "error");
  }
}

function getRetailZoneTemplates(layout, defaultNorm = 10) {
  const safeNorm = Math.max(1, Math.round(Number(defaultNorm) || 10));
  const mk = (id, name, rx1, ry1, rx2, ry2) => ({
    id,
    name,
    rx1,
    ry1,
    rx2,
    ry2,
    targetClass: "any",
    norm: safeNorm,
  });

  if (layout === "full") {
    return [mk("z1", "Весь стеллаж", 0, 0, 1, 1)];
  }
  if (layout === "3_rows") {
    return [
      mk("z1", "Полка 1 (верх)", 0, 0, 1, 1 / 3),
      mk("z2", "Полка 2 (центр)", 0, 1 / 3, 1, 2 / 3),
      mk("z3", "Полка 3 (низ)", 0, 2 / 3, 1, 1),
    ];
  }
  if (layout === "grid_2x2") {
    return [
      mk("z1", "Зона 1 (верх-лево)", 0, 0, 0.5, 0.5),
      mk("z2", "Зона 2 (верх-право)", 0.5, 0, 1, 0.5),
      mk("z3", "Зона 3 (низ-лево)", 0, 0.5, 0.5, 1),
      mk("z4", "Зона 4 (низ-право)", 0.5, 0.5, 1, 1),
    ];
  }
  if (layout === "custom") {
    return [];
  }
  return [
    mk("z1", "Полка 1 (верх)", 0, 0, 1, 0.5),
    mk("z2", "Полка 2 (низ)", 0, 0.5, 1, 1),
  ];
}

function isDetectionInZone(cx, cy, zone) {
  const inX = cx >= zone.rx1 && (zone.rx2 >= 1 ? cx <= 1 : cx <= zone.rx2);
  const inY = cy >= zone.ry1 && (zone.ry2 >= 1 ? cy <= 1 : cy <= zone.ry2);
  return inX && inY;
}

function computeRetailZones(analyzeData, zoneSpecsOrLayout, norm) {
  const specs = Array.isArray(zoneSpecsOrLayout)
    ? zoneSpecsOrLayout
    : getRetailZoneTemplates(zoneSpecsOrLayout, norm);
  const imgW = Math.max(1, Number(analyzeData.width) || 1);
  const imgH = Math.max(1, Number(analyzeData.height) || 1);
  const fallbackNorm = Math.max(1, Math.round(Number(norm) || 10));
  const detections = analyzeData.detections || [];

  return specs.map((tpl) => {
    const counts = { apple: 0, banana: 0, pear: 0, orange: 0 };
    const misplacedCounts = { apple: 0, banana: 0, pear: 0, orange: 0 };
    const targetClass = CLASS_NAMES.includes(tpl.targetClass) ? tpl.targetClass : "any";
    const zoneNorm = Math.max(1, Math.round(Number(tpl.norm) || fallbackNorm));
    let totalInZone = 0;
    let misplacedCount = 0;

    detections.forEach((det) => {
      const [x1, y1, x2, y2] = det.bbox_xyxy;
      const cx = (x1 + x2) * 0.5 / imgW;
      const cy = (y1 + y2) * 0.5 / imgH;
      if (isDetectionInZone(cx, cy, tpl)) {
        totalInZone += 1;
        if (det.class_name in counts) counts[det.class_name] += 1;
        if (targetClass !== "any" && det.class_name !== targetClass) {
          misplacedCount += 1;
          if (det.class_name in misplacedCounts) misplacedCounts[det.class_name] += 1;
        }
      }
    });

    const targetCount = targetClass === "any" ? totalInZone : counts[targetClass] || 0;
    const pct = Math.min(100, Math.round((targetCount / zoneNorm) * 100));
    let status = "ok";
    let statusText = "Норма";
    if (pct < 35) {
      status = "crit";
      statusText = "Пополнить!";
    } else if (pct < 70) {
      status = "warn";
      statusText = "Заканчивается";
    }

    return {
      ...tpl,
      targetClass,
      counts,
      totalInZone,
      count: targetCount,
      misplacedCount,
      misplacedCounts,
      norm: zoneNorm,
      pct,
      status,
      statusText,
    };
  });
}

function computeMisplacedDetections(analyzeData, evaluatedZones) {
  const result = {};
  if (!analyzeData || !evaluatedZones || !evaluatedZones.length) return result;
  const imgW = Math.max(1, Number(analyzeData.width) || 1);
  const imgH = Math.max(1, Number(analyzeData.height) || 1);
  const typedZones = evaluatedZones
    .filter((z) => z.targetClass && z.targetClass !== "any")
    .slice()
    .sort((a, b) => (a.rx2 - a.rx1) * (a.ry2 - a.ry1) - (b.rx2 - b.rx1) * (b.ry2 - b.ry1));

  if (!typedZones.length) return result;

  (analyzeData.detections || []).forEach((det, idx) => {
    const [x1, y1, x2, y2] = det.bbox_xyxy;
    const cx = (x1 + x2) * 0.5 / imgW;
    const cy = (y1 + y2) * 0.5 / imgH;

    for (const zone of typedZones) {
      if (isDetectionInZone(cx, cy, zone)) {
        if (det.class_name !== zone.targetClass) {
          result[idx] = {
            zoneId: zone.id,
            zoneName: zone.name,
            expectedClass: zone.targetClass,
            actualClass: det.class_name,
          };
        }
        break;
      }
    }
  });
  return result;
}

function formatMisplacedBreakdown(misplacedCounts) {
  return CLASS_NAMES.filter((c) => (misplacedCounts[c] || 0) > 0)
    .map((c) => `${getClassDisplayName(c, true)} ×${misplacedCounts[c]}`)
    .join(", ");
}

function buildRetailReportText() {
  if (!state.currentAnalyze || !state.retailZones.length) return "";
  const lines = state.retailZones.map((z) => {
    const targetSuffix =
      z.targetClass && z.targetClass !== "any" ? ` [${getClassDisplayName(z.targetClass, true)}]` : "";
    const breakdown = CLASS_NAMES.filter((c) => z.counts[c] > 0)
      .map((c) => `${getClassDisplayName(c, true)} ${z.counts[c]}`)
      .join(", ");
    const misText =
      z.misplacedCount > 0 ? `; ⚠ не там: ${formatMisplacedBreakdown(z.misplacedCounts)}` : "";
    return `${z.name}${targetSuffix}: ${z.count}/${z.norm} (${z.pct}%, ${z.statusText}${breakdown ? ` — ${breakdown}` : ""}${misText})`;
  });
  return `[Витрина · ${state.currentAnalyze.original_filename}] ${lines.join("; ")}`;
}

function syncRetailHeaderAndCanvas() {
  const badgeEl = document.getElementById("retail-overall-badge");
  const misBannerEl = document.getElementById("retail-misplaced-banner");
  const drawBtn = document.getElementById("btn-retail-draw-zone");
  const clearBtn = document.getElementById("btn-retail-clear-zones");
  const toNoteBtn = document.getElementById("btn-retail-to-note");
  const copyBtn = document.getElementById("btn-retail-copy");

  document.querySelectorAll(".retail-layout-btn").forEach((b) => {
    b.classList.toggle("active", state.retailLayout !== "custom" && b.dataset.layout === state.retailLayout);
  });
  saveRetailConfig();

  if (drawBtn) drawBtn.disabled = !state.currentAnalyze;
  if (clearBtn) clearBtn.disabled = !state.retailZoneSpecs.length;

  if (!state.currentAnalyze) {
    state.retailZones = [];
    state.retailMisplaced = {};
    if (analyzeCanvas) analyzeCanvas.setOverlayZones([], {});
    badgeEl.textContent = "Ожидает фото";
    badgeEl.className = "metric-chip muted";
    if (misBannerEl) misBannerEl.classList.add("hidden");
    toNoteBtn.disabled = true;
    copyBtn.disabled = true;
    return false;
  }

  state.retailZones = computeRetailZones(
    state.currentAnalyze,
    state.retailZoneSpecs,
    state.retailNorm
  );
  state.retailMisplaced = computeMisplacedDetections(state.currentAnalyze, state.retailZones);

  if (analyzeCanvas) {
    analyzeCanvas.setOverlayZones(
      state.productMode === "retail" ? state.retailZones : [],
      state.productMode === "retail" ? state.retailMisplaced : {}
    );
  }

  const totalMisplaced = Object.keys(state.retailMisplaced).length;
  const critCount = state.retailZones.filter((z) => z.status === "crit").length;

  if (!state.retailZones.length) {
    badgeEl.textContent = "Зоны не заданы";
    badgeEl.className = "metric-chip muted";
  } else {
    const avgPct = Math.round(
      state.retailZones.reduce((s, z) => s + z.pct, 0) / state.retailZones.length
    );
    if (totalMisplaced > 0 && critCount > 0) {
      badgeEl.textContent = `Не там: ${totalMisplaced} · Дефицит: ${critCount}`;
      badgeEl.className = "metric-chip alert";
    } else if (totalMisplaced > 0) {
      badgeEl.textContent = `Не на месте: ${totalMisplaced} шт.`;
      badgeEl.className = "metric-chip alert";
    } else if (critCount > 0) {
      badgeEl.textContent = `Дефицит зон: ${critCount}`;
      badgeEl.className = "metric-chip";
    } else {
      badgeEl.textContent = `Загрузка: ${avgPct}%`;
      badgeEl.className = "metric-chip muted";
    }
  }

  if (misBannerEl) {
    if (totalMisplaced > 0) {
      misBannerEl.textContent =
        `⚠ Пересортица: ${totalMisplaced} плод(а) лежат не на своей полке (выделены красной рамкой на фото).`;
      misBannerEl.classList.remove("hidden");
    } else {
      misBannerEl.classList.add("hidden");
    }
  }

  toNoteBtn.disabled = !state.retailZones.length;
  copyBtn.disabled = !state.retailZones.length;
  return true;
}

function updateRetailZoneCardInPlace(idx) {
  const z = state.retailZones[idx];
  const card = document.querySelector(`.retail-zone-card[data-zone-idx="${idx}"]`);
  if (!z || !card) return;
  const statusEl = card.querySelector(".rz-status");
  const fillEl = card.querySelector(".rz-fill");
  const countEl = card.querySelector(".rz-fact-wrap");
  if (statusEl) {
    statusEl.className = `rz-status ${z.status}`;
    statusEl.textContent = `${z.statusText} · ${z.pct}%`;
  }
  if (fillEl) {
    fillEl.className = `rz-fill ${z.status}`;
    fillEl.style.width = `${z.pct}%`;
  }
  if (countEl) {
    const prefix =
      z.targetClass !== "any" ? `По плану (${getClassDisplayName(z.targetClass, true)})` : "Факт";
    countEl.innerHTML = `${escapeHtml(prefix)}: <strong>${z.count}</strong> / норма ${z.norm} шт.`;
  }
}

function renderRetailAudit() {
  const listEl = document.getElementById("retail-zones-list");
  if (!syncRetailHeaderAndCanvas()) {
    listEl.innerHTML =
      '<p class="muted-placeholder">Загрузите фото витрины, чтобы разметить полки вручную и проверить правильность выкладки.</p>';
    return;
  }

  if (!state.retailZones.length) {
    listEl.innerHTML =
      '<p class="muted-placeholder">Нет активных полок. Нажмите «+ Нарисовать полку» и выделите квадрат прямо на фото или выберите шаблон выше.</p>';
    return;
  }

  listEl.innerHTML = state.retailZones
    .map((z, idx) => {
      const breakdown = CLASS_NAMES.filter((c) => z.counts[c] > 0)
        .map((c) => `${getClassDisplayName(c, true)}: ${z.counts[c]}`)
        .join(" · ");
      const factPrefix =
        z.targetClass !== "any" ? `По плану (${getClassDisplayName(z.targetClass, true)})` : "Факт";
      const misText = z.misplacedCount > 0 ? formatMisplacedBreakdown(z.misplacedCounts) : "";
      const optionHtml = [
        { val: "any", label: "Любой фрукт" },
        ...CLASS_NAMES.map((c) => ({ val: c, label: getClassDisplayName(c, true) })),
      ]
        .map(
          (opt) =>
            `<option value="${opt.val}"${z.targetClass === opt.val ? " selected" : ""}>${escapeHtml(opt.label)}</option>`
        )
        .join("");

      return `
        <div class="retail-zone-card${z.misplacedCount > 0 ? " has-misplaced" : ""}" data-zone-idx="${idx}" data-zone-id="${escapeHtml(z.id)}">
          <div class="rz-head">
            <input
              type="text"
              class="rz-name-input"
              data-zone-idx="${idx}"
              value="${escapeHtml(z.name)}"
              maxlength="40"
              aria-label="Название полки"
            />
            <div class="rz-head-right">
              <span class="rz-status ${z.status}">${escapeHtml(z.statusText)} · ${z.pct}%</span>
              <button type="button" class="rz-del-btn" data-zone-idx="${idx}" title="Удалить полку" aria-label="Удалить полку">×</button>
            </div>
          </div>

          <div class="rz-config-row">
            <label class="rz-target-wrap">
              <span class="rz-cfg-label">Товар:</span>
              <select class="rz-target-select" data-zone-idx="${idx}" aria-label="Целевой фрукт полки">
                ${optionHtml}
              </select>
            </label>
            <label class="rz-norm-inline">
              <span class="rz-cfg-label">Норма:</span>
              <input
                type="number"
                class="mass-input rz-norm-input"
                data-zone-idx="${idx}"
                min="1"
                max="500"
                step="1"
                value="${z.norm}"
                aria-label="Норма полки"
              />
            </label>
          </div>

          <div class="rz-track">
            <div class="rz-fill ${z.status}" style="width: ${z.pct}%"></div>
          </div>

          <div class="rz-meta">
            <span class="rz-fact-wrap">${escapeHtml(factPrefix)}: <strong>${z.count}</strong> / норма ${z.norm} шт.</span>
            <span>${escapeHtml(breakdown || "Фруктов в зоне нет")}</span>
          </div>

          ${
            z.misplacedCount > 0
              ? `<div class="rz-misplaced-alert">⚠ Не на месте (${z.misplacedCount} шт.): ${escapeHtml(misText)}</div>`
              : ""
          }
        </div>
      `;
    })
    .join("");
}

function setRetailDrawMode(enabled) {
  const next = Boolean(enabled) && Boolean(state.currentAnalyze) && state.productMode === "retail";
  state.isDrawingRetailZone = next;
  const drawBtn = document.getElementById("btn-retail-draw-zone");
  const hintEl = document.getElementById("retail-draw-hint");
  if (drawBtn) {
    drawBtn.classList.toggle("active", next);
    drawBtn.textContent = next ? "✓ Завершить рисование" : "+ Нарисовать полку";
  }
  if (hintEl) {
    hintEl.classList.toggle("hidden", !next);
  }
  if (next && analyzeCanvas && analyzeCanvas.layerMode === "original") {
    analyzeCanvas.setLayerMode("boxes_labels");
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.layer === "boxes_labels");
    });
  }
  if (analyzeCanvas) {
    analyzeCanvas.setZoneDrawMode(
      next,
      next
        ? (rect) => {
            if (state.retailLayout !== "custom") {
              state.retailLayout = "custom";
              state.retailZoneSpecs = [];
            }
            const idxNum = state.retailZoneSpecs.length + 1;
            state.retailZoneSpecs.push({
              id: nextCustomZoneId(),
              name: `Полка ${idxNum}`,
              rx1: rect.rx1,
              ry1: rect.ry1,
              rx2: rect.rx2,
              ry2: rect.ry2,
              targetClass: "any",
              norm: Math.max(1, Math.round(Number(state.retailNorm) || 10)),
            });
            renderRetailAudit();
            showToast(`Добавлена Полка ${idxNum} — можно выбрать её фрукт справа`, "success");
          }
        : null
    );
  }
}

function applyProductMode(mode) {
  state.productMode = mode === "retail" ? "retail" : "diary";
  if (state.productMode !== "retail") {
    setRetailDrawMode(false);
  }
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === state.productMode);
  });
  document.getElementById("diary-kbju-card").classList.toggle("hidden", state.productMode !== "diary");
  document.getElementById("retail-audit-card").classList.toggle("hidden", state.productMode !== "retail");
  if (analyzeCanvas) {
    analyzeCanvas.setOverlayZones(
      state.productMode === "retail" ? state.retailZones : [],
      state.productMode === "retail" ? state.retailMisplaced : {}
    );
  }
}

async function handleAnalyzeFile(file) {
  if (!file) return;
  const dropzone = document.getElementById("dropzone");
  const stage = document.getElementById("canvas-stage");
  const overlay = document.getElementById("analyze-loading");
  const pickBtn = document.getElementById("btn-pick-another");
  const dlBtn = document.getElementById("btn-download-canvas");

  dropzone.classList.add("hidden");
  stage.classList.remove("hidden");
  pickBtn.classList.remove("hidden");
  if (dlBtn) dlBtn.classList.remove("hidden");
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
    renderRetailAudit();

    document.getElementById("scene-note").disabled = false;
    document.getElementById("btn-save-scene").disabled = false;
    showToast(`Анализ завершён: найдено ${data.total_count} объектов`, "success");
  } catch (err) {
    showToast(err.message || "Ошибка анализа изображения", "error");
    if (!state.currentAnalyze) {
      dropzone.classList.remove("hidden");
      stage.classList.add("hidden");
      pickBtn.classList.add("hidden");
      if (dlBtn) dlBtn.classList.add("hidden");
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
  if (tabName !== "analyze") {
    setRetailDrawMode(false);
  }
  if (tabName === "history") {
    loadTodayDiary();
    loadHistory().catch((err) => showToast(err.message, "error"));
  } else if (tabName === "debug") {
    if (debugCanvas && debugCanvas.image) debugCanvas.render();
  } else if (analyzeCanvas && analyzeCanvas.image) {
    analyzeCanvas.render();
  }
}

/* Debug & Batch Evaluation Module */
function isDebugImageName(name) {
  return /\.(jpe?g|png)$/i.test(name);
}

function isDebugLabelName(name) {
  return /\.(txt|json)$/i.test(name);
}

function summarizeQueuedDebugFiles() {
  let images = 0;
  let txtLabels = 0;
  let jsonLabels = 0;
  state.debugQueuedFiles.forEach((f) => {
    if (isDebugImageName(f.name)) images += 1;
    else if (/\.txt$/i.test(f.name)) txtLabels += 1;
    else if (/\.json$/i.test(f.name)) jsonLabels += 1;
  });
  return { images, txtLabels, jsonLabels };
}

function renderDebugQueueUI() {
  const { images, txtLabels, jsonLabels } = summarizeQueuedDebugFiles();
  const summaryEl = document.getElementById("debug-queue-summary");
  const clearBtn = document.getElementById("btn-debug-clear-queue");
  const runBtn = document.getElementById("btn-debug-run");
  if (!summaryEl) return;

  if (!images && !txtLabels && !jsonLabels) {
    summaryEl.textContent = "Очередь пуста · выберите файлы или целую папку";
  } else {
    summaryEl.textContent =
      `В очереди: ${images} фото · ${txtLabels} YOLO .txt · ${jsonLabels} COCO .json`;
  }
  if (clearBtn) clearBtn.disabled = state.debugQueuedFiles.length === 0;
  if (runBtn) runBtn.disabled = images === 0;
}

function addDebugFiles(fileList) {
  const byKey = new Map(state.debugQueuedFiles.map((f) => [`${f.name}::${f.size}`, f]));
  let added = 0;
  Array.from(fileList || []).forEach((file) => {
    if (!isDebugImageName(file.name) && !isDebugLabelName(file.name)) return;
    const key = `${file.name}::${file.size}`;
    if (!byKey.has(key)) {
      byKey.set(key, file);
      added += 1;
    }
  });
  state.debugQueuedFiles = Array.from(byKey.values());
  renderDebugQueueUI();
  if (added > 0) {
    showToast(`Добавлено файлов в очередь: ${added}`, "info");
  }
}

function setDebugMode(mode) {
  state.debugMode = mode === "eval" ? "eval" : "batch";
  document.querySelectorAll(".debug-mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.debugMode === state.debugMode);
  });
  document.getElementById("debug-iou-wrap").classList.toggle("hidden", state.debugMode !== "eval");
  document.getElementById("debug-empty-wrap").classList.toggle("hidden", state.debugMode !== "eval");
  document.getElementById("btn-debug-run").textContent =
    state.debugMode === "eval" ? "Запустить проверку GT" : "Запустить прогон";
}

function triggerClientDownload(content, mimeType, filename) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvCell(val) {
  const s = String(val ?? "");
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}

function exportDebugCountsCsv() {
  const res = state.debugResult;
  if (!res || !res.items || !res.items.length) return;
  const isEval = res.mode === "eval";
  const header = isEval
    ? ["filename", "has_label", "gt_total", "pred_total", "tp", "fp", "fn", ...CLASS_NAMES]
    : ["filename", ...CLASS_NAMES, "total", "inference_ms"];
  const rows = res.items.map((item) => {
    if (isEval) {
      return [
        item.filename,
        item.has_label,
        item.gt_count,
        item.pred_count,
        item.tp,
        item.fp,
        item.fn,
        ...CLASS_NAMES.map((c) => item.pred_counts[c] || 0),
      ];
    }
    return [
      item.filename,
      ...CLASS_NAMES.map((c) => item.counts[c] || 0),
      item.total_count,
      item.inference_ms,
    ];
  });
  const csv = "\uFEFF" + [header, ...rows].map((r) => r.map(csvCell).join(",")).join("\n");
  triggerClientDownload(csv, "text/csv;charset=utf-8", "fruitlens_debug_counts.csv");
}

function exportDebugBoxesCsv() {
  const res = state.debugResult;
  if (!res || !res.items || !res.items.length) return;
  const header = ["filename", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"];
  const rows = [];
  res.items.forEach((item) => {
    (item.detections || []).forEach((d) => {
      rows.push([
        item.filename,
        d.class_id,
        d.class_name,
        d.confidence,
        d.bbox_xyxy[0],
        d.bbox_xyxy[1],
        d.bbox_xyxy[2],
        d.bbox_xyxy[3],
      ]);
    });
  });
  const csv = "\uFEFF" + [header, ...rows].map((r) => r.map(csvCell).join(",")).join("\n");
  triggerClientDownload(csv, "text/csv;charset=utf-8", "fruitlens_debug_boxes.csv");
}

function exportDebugJson() {
  const res = state.debugResult;
  if (!res) return;
  triggerClientDownload(
    JSON.stringify(res.data, null, 2) + "\n",
    "application/json;charset=utf-8",
    res.mode === "eval" ? "fruitlens_debug_eval.json" : "fruitlens_debug_batch.json"
  );
}

function selectDebugItem(filteredIdx, filteredItems) {
  const item = filteredItems[filteredIdx];
  if (!item || !debugCanvas) return;
  state.debugSelectedIdx = filteredIdx;

  document.querySelectorAll(".debug-item-row").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.filteredIdx) === filteredIdx);
  });

  const gtBoxes = state.debugResult && state.debugResult.mode === "eval" ? item.gt_boxes || [] : [];
  debugCanvas.load(item.preview_url, item.detections || [], gtBoxes).catch(() => {});

  const metaEl = document.getElementById("debug-canvas-meta");
  if (metaEl) {
    if (state.debugResult && state.debugResult.mode === "eval") {
      metaEl.innerHTML =
        `<strong>${escapeHtml(item.filename)}</strong> · GT: ${item.gt_count} · Pred: ${item.pred_count} · ` +
        `<span class="dbg-ok">TP ${item.tp}</span> / <span class="dbg-bad">FP ${item.fp}</span> / <span class="dbg-warn">FN ${item.fn}</span> · ${item.inference_ms.toFixed(1)} мс`;
    } else {
      metaEl.innerHTML =
        `<strong>${escapeHtml(item.filename)}</strong> · ${item.width}×${item.height} · Объектов: ${item.total_count} · ${item.inference_ms.toFixed(1)} мс`;
    }
  }
}

function getFilteredDebugItems() {
  const res = state.debugResult;
  if (!res || !res.items) return [];
  const f = state.debugFilter;
  if (res.mode === "eval") {
    if (f === "errors") return res.items.filter((i) => i.fp > 0 || i.fn > 0);
    if (f === "fp") return res.items.filter((i) => i.fp > 0);
    if (f === "fn") return res.items.filter((i) => i.fn > 0);
    if (f === "clean") return res.items.filter((i) => i.fp === 0 && i.fn === 0);
    return res.items;
  }
  if (f === "nonempty") return res.items.filter((i) => i.total_count > 0);
  if (f === "empty") return res.items.filter((i) => i.total_count === 0);
  return res.items;
}

function renderDebugItemsList() {
  const listEl = document.getElementById("debug-items-list");
  const countBadge = document.getElementById("debug-items-count-badge");
  const filtered = getFilteredDebugItems();
  if (countBadge) countBadge.textContent = String(filtered.length);

  if (!filtered.length) {
    listEl.innerHTML = '<li class="detections-empty">Нет кадров по выбранному фильтру.</li>';
    return;
  }

  const isEval = state.debugResult && state.debugResult.mode === "eval";
  listEl.innerHTML = filtered
    .map((item, idx) => {
      if (isEval) {
        const hasErr = item.fp > 0 || item.fn > 0;
        const badgeCls = hasErr ? "bad" : "ok";
        const badgeTxt = hasErr ? `FP:${item.fp} FN:${item.fn}` : `OK (TP:${item.tp})`;
        return `
          <li class="debug-item-row" data-filtered-idx="${idx}">
            <div class="dbg-row-top">
              <span class="dbg-fname">${escapeHtml(item.filename)}</span>
              <span class="dbg-badge ${badgeCls}">${badgeTxt}</span>
            </div>
            <div class="dbg-row-sub">GT: ${item.gt_count} · Pred: ${item.pred_count} · ${item.inference_ms.toFixed(1)} мс</div>
          </li>
        `;
      }
      const clsPills = CLASS_NAMES.filter((c) => (item.counts[c] || 0) > 0)
        .map((c) => `${getClassDisplayName(c, true)}: ${item.counts[c]}`)
        .join(" · ");
      return `
        <li class="debug-item-row" data-filtered-idx="${idx}">
          <div class="dbg-row-top">
            <span class="dbg-fname">${escapeHtml(item.filename)}</span>
            <span class="dbg-badge ${item.total_count > 0 ? "ok" : "muted"}">${item.total_count} шт.</span>
          </div>
          <div class="dbg-row-sub">${escapeHtml(clsPills || "Пустой кадр (0 объектов)")} · ${item.inference_ms.toFixed(1)} мс</div>
        </li>
      `;
    })
    .join("");

  listEl.querySelectorAll(".debug-item-row").forEach((row) => {
    row.addEventListener("click", () => selectDebugItem(Number(row.dataset.filteredIdx), filtered));
  });

  selectDebugItem(0, filtered);
}

function renderDebugSummary() {
  const res = state.debugResult;
  if (!res) return;
  const wrap = document.getElementById("debug-results-wrap");
  const titleEl = document.getElementById("debug-summary-title");
  const kpiGrid = document.getElementById("debug-kpi-grid");
  const perClassWrap = document.getElementById("debug-per-class-wrap");
  const filterBar = document.getElementById("debug-filter-bar");
  const gtToggleWrap = document.getElementById("debug-gt-toggle-wrap");

  wrap.classList.remove("hidden");
  state.debugFilter = "all";

  if (res.mode === "eval") {
    const d = res.data;
    titleEl.textContent =
      `Проверка с разметкой · оценено ${d.evaluated_images} из ${d.total_images} (conf=${d.conf_threshold.toFixed(2)}, IoU=${d.iou_threshold.toFixed(2)})`;
    gtToggleWrap.classList.remove("hidden");

    const kpis = [
      ["mAP50", d.mAP50.toFixed(4)],
      ["mAP50:95", d.mAP50_95.toFixed(4)],
      ["Macro F1", d.macro_f1.toFixed(4)],
      ["Micro P / R", `${d.micro_precision.toFixed(3)} / ${d.micro_recall.toFixed(3)}`],
      ["Empty Clean", `${(d.empty_scene_clean_rate * 100).toFixed(1)}%`],
      ["MAE total", d.mae_total.toFixed(4)],
      ["Mean latency", `${d.avg_inference_ms.toFixed(1)} мс`],
    ];
    kpiGrid.innerHTML = kpis
      .map(
        ([lbl, val]) =>
          `<div class="debug-kpi-box"><span class="dbg-kpi-lbl">${lbl}</span><strong class="dbg-kpi-val">${val}</strong></div>`
      )
      .join("");

    const rowsHtml = CLASS_NAMES.map((cls) => {
      const m = d.per_class[cls] || {};
      return `
        <tr>
          <td><span class="class-dot dot-${cls}"></span> ${escapeHtml(getClassDisplayName(cls, true))} (${cls})</td>
          <td>${m.tp ?? 0}</td>
          <td>${m.fp ?? 0}</td>
          <td>${m.fn ?? 0}</td>
          <td>${Number(m.precision || 0).toFixed(4)}</td>
          <td>${Number(m.recall || 0).toFixed(4)}</td>
          <td><strong>${Number(m.f1 || 0).toFixed(4)}</strong></td>
          <td>${Number(m.mae || 0).toFixed(4)}</td>
        </tr>
      `;
    }).join("");

    perClassWrap.innerHTML = `
      <table class="debug-class-table">
        <thead>
          <tr><th>Класс</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>MAE</th></tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
    perClassWrap.classList.remove("hidden");

    filterBar.innerHTML = [
      ["all", `Все (${res.items.length})`],
      ["errors", `С ошибками (${res.items.filter((i) => i.fp > 0 || i.fn > 0).length})`],
      ["fp", `Ложные FP (${res.items.filter((i) => i.fp > 0).length})`],
      ["fn", `Пропуски FN (${res.items.filter((i) => i.fn > 0).length})`],
      ["clean", `Без ошибок (${res.items.filter((i) => i.fp === 0 && i.fn === 0).length})`],
    ]
      .map(
        ([k, label], idx) =>
          `<button type="button" class="filter-pill dbg-filter-btn${idx === 0 ? " active" : ""}" data-dbg-filter="${k}">${label}</button>`
      )
      .join("");
  } else {
    const d = res.data;
    titleEl.textContent = `Пакетный прогон · ${d.total_images} фото (conf=${d.conf_threshold.toFixed(2)})`;
    gtToggleWrap.classList.add("hidden");
    perClassWrap.classList.add("hidden");

    const kpis = [
      ["Фото", String(d.total_images)],
      ["Всего плодов", String(d.total_objects)],
      ["Пустых кадров", String(d.empty_images)],
      ["Яблоки", String(d.counts.apple || 0)],
      ["Бананы", String(d.counts.banana || 0)],
      ["Груши", String(d.counts.pear || 0)],
      ["Апельсины", String(d.counts.orange || 0)],
      ["Ср. время", `${d.avg_inference_ms.toFixed(1)} мс`],
    ];
    kpiGrid.innerHTML = kpis
      .map(
        ([lbl, val]) =>
          `<div class="debug-kpi-box"><span class="dbg-kpi-lbl">${lbl}</span><strong class="dbg-kpi-val">${val}</strong></div>`
      )
      .join("");

    filterBar.innerHTML = [
      ["all", `Все (${res.items.length})`],
      ["nonempty", `С фруктами (${res.items.filter((i) => i.total_count > 0).length})`],
      ["empty", `Пустые (${res.items.filter((i) => i.total_count === 0).length})`],
    ]
      .map(
        ([k, label], idx) =>
          `<button type="button" class="filter-pill dbg-filter-btn${idx === 0 ? " active" : ""}" data-dbg-filter="${k}">${label}</button>`
      )
      .join("");
  }

  filterBar.querySelectorAll(".dbg-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      filterBar.querySelectorAll(".dbg-filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.debugFilter = btn.dataset.dbgFilter;
      renderDebugItemsList();
    });
  });

  renderDebugItemsList();
}

async function runDebugJob() {
  const { images } = summarizeQueuedDebugFiles();
  if (!images) {
    showToast("Добавьте хотя бы одно изображение JPEG или PNG", "error");
    return;
  }

  const runBtn = document.getElementById("btn-debug-run");
  const prevLabel = runBtn.textContent;
  runBtn.disabled = true;
  runBtn.textContent = "Обработка...";

  try {
    const formData = new FormData();
    const isEval = state.debugMode === "eval";
    const confRaw = Number(document.getElementById("debug-conf-input").value);
    if (Number.isFinite(confRaw) && confRaw >= 0.01 && confRaw <= 0.99) {
      formData.append("conf", String(confRaw));
    }

    if (isEval) {
      const iouRaw = Number(document.getElementById("debug-iou-input").value);
      if (Number.isFinite(iouRaw) && iouRaw >= 0.1 && iouRaw <= 0.95) {
        formData.append("iou", String(iouRaw));
      }
      formData.append(
        "treat_unlabeled_as_empty",
        String(Boolean(document.getElementById("debug-unlabeled-empty").checked))
      );
      state.debugQueuedFiles.forEach((f) => formData.append("files", f, f.name));
      const data = await fetchJson("/api/debug/evaluate", { method: "POST", body: formData });
      state.debugResult = { mode: "eval", data, items: data.items || [] };
      showToast(
        `Проверка завершена: mAP50=${data.mAP50.toFixed(3)} · Macro F1=${data.macro_f1.toFixed(3)}`,
        "success"
      );
    } else {
      state.debugQueuedFiles
        .filter((f) => isDebugImageName(f.name))
        .forEach((f) => formData.append("files", f, f.name));
      const data = await fetchJson("/api/debug/batch", { method: "POST", body: formData });
      state.debugResult = { mode: "batch", data, items: data.items || [] };
      showToast(
        `Прогон завершён: ${data.total_images} фото, найдено ${data.total_objects} плодов`,
        "success"
      );
    }
    renderDebugSummary();
  } catch (err) {
    showToast(err.message || "Ошибка пакетной обработки", "error");
  } finally {
    runBtn.disabled = summarizeQueuedDebugFiles().images === 0;
    runBtn.textContent = prevLabel;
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
  debugCanvas = new FruitCanvasRenderer(
    document.getElementById("debug-canvas"),
    null,
    { useRussianLabels: true, showConfidence: true, alwaysShowIndexInLabels: true }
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
  const dlCanvasBtn = document.getElementById("btn-download-canvas");
  if (dlCanvasBtn) dlCanvasBtn.addEventListener("click", downloadCanvasSnapshot);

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

  // Product mode switcher (Diary vs Retail Shelf Audit) & Retail controls
  state.retailZoneSpecs = loadRetailConfig();
  document.getElementById("retail-norm-input").value = String(state.retailNorm);
  document.querySelectorAll(".retail-layout-btn").forEach((b) => {
    b.classList.toggle("active", state.retailLayout !== "custom" && b.dataset.layout === state.retailLayout);
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyProductMode(btn.dataset.mode));
  });
  document.querySelectorAll(".retail-layout-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRetailDrawMode(false);
      state.retailLayout = btn.dataset.layout;
      state.retailZoneSpecs = getRetailZoneTemplates(state.retailLayout, state.retailNorm);
      renderRetailAudit();
    });
  });
  document.getElementById("retail-norm-input").addEventListener("input", (ev) => {
    const val = Math.max(1, Math.round(Number(ev.target.value) || 10));
    state.retailNorm = val;
    state.retailZoneSpecs.forEach((z) => {
      z.norm = val;
    });
    renderRetailAudit();
  });
  document.getElementById("btn-retail-draw-zone").addEventListener("click", () => {
    setRetailDrawMode(!state.isDrawingRetailZone);
  });
  document.getElementById("btn-retail-clear-zones").addEventListener("click", () => {
    setRetailDrawMode(false);
    state.retailLayout = "custom";
    state.retailZoneSpecs = [];
    if (analyzeCanvas) analyzeCanvas.setHighlightedZoneId(null);
    renderRetailAudit();
  });

  const retailZonesList = document.getElementById("retail-zones-list");
  retailZonesList.addEventListener("input", (ev) => {
    const target = ev.target;
    const idx = Number(target.dataset.zoneIdx);
    if (!Number.isInteger(idx) || !state.retailZoneSpecs[idx]) return;
    if (target.classList.contains("rz-name-input")) {
      state.retailZoneSpecs[idx].name = target.value || `Полка ${idx + 1}`;
      syncRetailHeaderAndCanvas();
    } else if (target.classList.contains("rz-norm-input")) {
      state.retailZoneSpecs[idx].norm = Math.max(1, Math.round(Number(target.value) || 1));
      syncRetailHeaderAndCanvas();
      updateRetailZoneCardInPlace(idx);
    }
  });
  retailZonesList.addEventListener("change", (ev) => {
    const target = ev.target;
    const idx = Number(target.dataset.zoneIdx);
    if (!Number.isInteger(idx) || !state.retailZoneSpecs[idx]) return;
    if (target.classList.contains("rz-target-select")) {
      state.retailZoneSpecs[idx].targetClass = target.value;
      renderRetailAudit();
    } else if (target.classList.contains("rz-name-input")) {
      state.retailZoneSpecs[idx].name = target.value.trim() || `Полка ${idx + 1}`;
      renderRetailAudit();
    } else if (target.classList.contains("rz-norm-input")) {
      state.retailZoneSpecs[idx].norm = Math.max(1, Math.round(Number(target.value) || 1));
      renderRetailAudit();
    }
  });
  retailZonesList.addEventListener("click", (ev) => {
    const delBtn = ev.target.closest(".rz-del-btn");
    if (!delBtn) return;
    const idx = Number(delBtn.dataset.zoneIdx);
    if (!Number.isInteger(idx) || !state.retailZoneSpecs[idx]) return;
    state.retailZoneSpecs.splice(idx, 1);
    state.retailLayout = "custom";
    if (analyzeCanvas) analyzeCanvas.setHighlightedZoneId(null);
    renderRetailAudit();
  });
  retailZonesList.addEventListener("mouseover", (ev) => {
    const card = ev.target.closest(".retail-zone-card");
    if (analyzeCanvas) analyzeCanvas.setHighlightedZoneId(card ? card.dataset.zoneId : null);
  });
  retailZonesList.addEventListener("mouseleave", () => {
    if (analyzeCanvas) analyzeCanvas.setHighlightedZoneId(null);
  });

  document.getElementById("btn-retail-to-note").addEventListener("click", () => {
    const txt = buildRetailReportText();
    if (!txt) return;
    const noteEl = document.getElementById("scene-note");
    noteEl.value = txt;
    noteEl.focus();
    showToast("Отчёт по полкам добавлен в заметку сцены", "success");
  });
  document.getElementById("btn-retail-copy").addEventListener("click", () => {
    const txt = buildRetailReportText();
    if (txt) {
      copyTextToClipboard(
        txt,
        "Отчёт по полкам скопирован в буфер обмена",
        "Не удалось скопировать отчёт"
      );
    }
  });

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
    if (debugCanvas && debugCanvas.image) debugCanvas.render();
  });

  // Debug & Batch Evaluation listeners
  document.querySelectorAll(".debug-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDebugMode(btn.dataset.debugMode));
  });
  const dbgFileInput = document.getElementById("debug-file-input");
  const dbgDirInput = document.getElementById("debug-dir-input");
  const dbgDropzone = document.getElementById("debug-dropzone");
  document.getElementById("btn-debug-pick-files").addEventListener("click", (ev) => {
    ev.stopPropagation();
    dbgFileInput.click();
  });
  document.getElementById("btn-debug-pick-dir").addEventListener("click", (ev) => {
    ev.stopPropagation();
    dbgDirInput.click();
  });
  dbgFileInput.addEventListener("change", () => {
    if (dbgFileInput.files && dbgFileInput.files.length) {
      addDebugFiles(dbgFileInput.files);
      dbgFileInput.value = "";
    }
  });
  dbgDirInput.addEventListener("change", () => {
    if (dbgDirInput.files && dbgDirInput.files.length) {
      addDebugFiles(dbgDirInput.files);
      dbgDirInput.value = "";
    }
  });
  ["dragenter", "dragover"].forEach((evt) => {
    dbgDropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dbgDropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dbgDropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dbgDropzone.classList.remove("drag-over");
    });
  });
  dbgDropzone.addEventListener("drop", (ev) => {
    if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files.length) {
      addDebugFiles(ev.dataTransfer.files);
    }
  });
  document.getElementById("btn-debug-clear-queue").addEventListener("click", () => {
    state.debugQueuedFiles = [];
    state.debugResult = null;
    document.getElementById("debug-results-wrap").classList.add("hidden");
    renderDebugQueueUI();
  });
  document.getElementById("btn-debug-run").addEventListener("click", runDebugJob);
  document.getElementById("btn-debug-export-counts").addEventListener("click", exportDebugCountsCsv);
  document.getElementById("btn-debug-export-boxes").addEventListener("click", exportDebugBoxesCsv);
  document.getElementById("btn-debug-export-json").addEventListener("click", exportDebugJson);

  document.querySelectorAll(".debug-layer-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".debug-layer-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      debugCanvas.setLayerMode(btn.dataset.layer);
    });
  });
  document.getElementById("debug-toggle-conf").addEventListener("change", (ev) => {
    debugCanvas.setShowConfidence(Boolean(ev.target.checked));
  });
  document.getElementById("debug-toggle-gt").addEventListener("change", (ev) => {
    debugCanvas.setShowGtBoxes(Boolean(ev.target.checked));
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
    if (ev.key === "Escape" && state.isDrawingRetailZone) {
      setRetailDrawMode(false);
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
