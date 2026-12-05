// Araç paneli: kaydırıcılar tools.json'dan OTOMATİK üretilir (araç adı kodda yok).
import { prepareTools, applyTools } from "./deform.js";
import { fmtValue, normUnit } from "./format.js";
import { VIEWS } from "./views.js";

export class ToolPanel {
  constructor(container, viewer, toolsJson, { onCommit, onChange } = {}) {
    this.container = container;
    this.viewer = viewer;
    this.toolsJson = toolsJson;
    this.tools = prepareTools(toolsJson);
    this.values = Object.fromEntries(this.tools.map((t) => [t.id, 0]));
    this.onCommit = onCommit || (() => {});
    this.onChange = onChange || (() => {});
    this.rows = {};
    this.raf = 0;
    this.render();
  }

  render() {
    this.container.innerHTML = "";
    for (const t of this.tools) {
      const unit = normUnit(t.unit);
      const viewLabel = VIEWS.find((v) => v.id === t.view)?.label || "";
      const row = document.createElement("div");
      row.className = "tool";
      row.innerHTML = `
        <div class="tool-head">
          <label for="tool-${t.id}">${t.label}</label>
          <span class="tool-value" aria-live="polite"></span>
          <button type="button" class="tool-reset" title="Bu aracı sıfırla" aria-label="${t.label} sıfırla">↺</button>
        </div>
        <input id="tool-${t.id}" type="range" min="${t.min}" max="${t.max}" step="${t.step ?? 0.1}" value="0" />
        <div class="tool-scale">
          <span>${fmtValue(t.min, unit)}</span>
          ${viewLabel ? `<button type="button" class="tool-view" title="Kamerayı bu araç için önerilen görünüme al">Görünüm: ${viewLabel}</button>` : "<span></span>"}
          <span>${fmtValue(t.max, unit)}</span>
        </div>`;
      const input = row.querySelector("input");
      // Kaydırıcı kamerayı oynatmaz: kullanıcının yakınlaştırdığı kadraj korunur. Önerilen görünüm (F7)
      // aracın altındaki "Görünüm: …" düğmesiyle istenince açılır.
      const focusTool = () => this.setActive(t.id);
      row.querySelector("button.tool-view")?.addEventListener("click", () => {
        this.setActive(t.id);
        this.viewer.goTo(t.view);
      });
      input.addEventListener("pointerdown", focusTool);
      input.addEventListener("focus", focusTool);
      input.addEventListener("input", () => {
        this.values[t.id] = parseFloat(input.value);
        this.update();
      });
      input.addEventListener("change", () => this.onCommit(this.getValues()));
      row.querySelector(".tool-reset").addEventListener("click", () => {
        if (!this.values[t.id]) return;
        this.values[t.id] = 0;
        this.sync();
        this.onCommit(this.getValues());
      });
      this.container.appendChild(row);
      this.rows[t.id] = { row, input, value: row.querySelector(".tool-value"), unit };
    }
    this.sync();
  }

  setActive(id) {
    for (const [tid, r] of Object.entries(this.rows)) r.row.classList.toggle("active", tid === id);
  }

  getValues() {
    return { ...this.values };
  }

  setValues(values) {
    for (const t of this.tools) this.values[t.id] = values?.[t.id] ?? 0;
    this.sync();
  }

  // Değerleri arayüze ve mesh'e yansıt
  sync() {
    for (const t of this.tools) {
      const r = this.rows[t.id];
      if (r) r.input.value = String(this.values[t.id]);
    }
    this.update();
  }

  update() {
    for (const t of this.tools) {
      const r = this.rows[t.id];
      if (!r) continue;
      const v = this.values[t.id];
      r.value.textContent = fmtValue(v, r.unit);
      r.row.classList.toggle("changed", v !== 0);
    }
    // aynı karede birden çok input olayı → tek deformasyon
    if (!this.raf) {
      this.raf = requestAnimationFrame(() => {
        this.raf = 0;
        applyTools(this.viewer.basePositions, this.viewer.positions(), this.tools, this.values);
        this.viewer.markDirty();
        this.onChange(this.getValues());
      });
    }
  }

  // Şablonlar: değerler 300 ms'de hedefe kayar
  animateTo(target, ms = 300) {
    const from = this.getValues();
    const to = Object.fromEntries(this.tools.map((t) => [t.id, target?.[t.id] ?? 0]));
    const t0 = performance.now();
    return new Promise((resolve) => {
      const step = (now) => {
        const k = Math.min(1, (now - t0) / ms);
        const e = 1 - Math.pow(1 - k, 3);
        for (const t of this.tools) this.values[t.id] = +(from[t.id] + (to[t.id] - from[t.id]) * e).toFixed(3);
        if (k >= 1) Object.assign(this.values, to);
        this.sync();
        if (k < 1) requestAnimationFrame(step); else resolve();
      };
      requestAnimationFrame(step);
    });
  }
}
