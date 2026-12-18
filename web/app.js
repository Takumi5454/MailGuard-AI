// Для всех форм показываем ошибки в одном месте, рядом с результатом.
async function request(url, options) {
  const status = document.querySelector("#status");
  status.textContent = "Идёт анализ…";
  try {
    const response = await fetch(url, options);
    if (!response.ok) {
      const error = await response.json();
      throw new Error(typeof error.detail === "string" ? error.detail : "Проверьте размер и формат данных");
    }
    status.textContent = "";
    return response;
  } catch (error) {
    status.textContent = error.message;
    document.querySelector("#result-area").classList.add("hidden");
    return null;
  }
}

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let lastJsonText = "";
let lastFileId = "analysis";

function esc(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function scoreColor(p, threshold = 0.5) {
  if (p >= threshold) return "#dc2626";
  return "#16a34a";
}

function renderFragmentInnerHtml(source, wordHighlights) {
  // Python считает символы Unicode, а JS индексирует строку в единицах UTF-16.
  // После символа за пределами BMP обычный slice сдвинул бы все метки.
  const text = Array.from(source);
  if (!wordHighlights || !wordHighlights.length) return esc(source);
  let out = "";
  let pos = 0;
  for (const h of wordHighlights) {
    const st = Math.max(pos, h.start);
    const en = Math.min(text.length, h.end);
    if (st > pos) out += esc(text.slice(pos, st).join(""));
    if (en > st) {
      const cls = h.type === "ai" ? "w-ai" : "w-human";
      out += `<mark class="${cls}" title="${esc(h.reason)}">${esc(text.slice(st, en).join(""))}</mark>`;
    }
    pos = Math.max(pos, en);
  }
  if (pos < text.length) out += esc(text.slice(pos).join(""));
  return out;
}

function buildHighlightedSpans(fragments, fullText) {
  const chars = Array.from(fullText);
  let cursor = 0;
  if (!fragments || !fragments.length) {
    return `<div class="muted">Текстовые фрагменты отсутствуют.</div>`;
  }
  // Пробелы и пустые строки между предложениями в разметку не входят.
  const result = fragments.map((f) => {
    const gap = esc(chars.slice(cursor, f.char_start).join(""));
    cursor = f.char_end;
    const p = f.ai_probability;
    const pct = Math.round(p * 100);
    const cls = f.label === "AI-Generated" ? "seg-ai" : "seg-human";
    const authorRu = f.label === "AI-Generated" ? "ИИ" : "Человек";
    const tip = `${authorRu} (${pct}%) · зона: ${f.zone} · символы ${f.char_start}–${f.char_end} · ${(f.key_signals || []).join(", ")}`;
    const inner = renderFragmentInnerHtml(f.text, f.word_highlights);
    return gap + `<span class="seg ${cls}" title="${esc(tip)}">${inner}</span>`;
  }).join("");
  return result + esc(chars.slice(cursor).join(""));
}

function renderEmailResult(data, inlineMode = false) {
  const area = $("#result-area");
  area.classList.remove("hidden");

  const pct = Math.round(data.ai_index * 100);
  const mb = data.model_breakdown || {};
  const fmtProb = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);

  // В режиме «Текст» подсвечиваем прямо внутри основного текстового поля
  if (inlineMode) {
    $("#text-editor-wrap").classList.add("hidden");
    $("#text-highlighted-wrap").classList.remove("hidden");
    $("#btn-edit-text").classList.remove("hidden");
    $("#text-inline-canvas").innerHTML = buildHighlightedSpans(data.fragments, data.full_text);
  }

  const zonesRows = (data.zones || []).map((z) => `
    <tr>
      <td><strong>${esc(z.zone_ru)}</strong></td>
      <td class="muted">[${z.char_start}:${z.char_end}]</td>
      <td style="color:${z.is_flagged ? "#dc2626" : "#16a34a"};font-weight:600;">${Math.round(z.ai_probability * 100)}%</td>
      <td class="muted">${esc((z.reasons || []).join(", "))}</td>
    </tr>
  `).join("");

  const htmlSection = data.html_assessment && data.html_assessment.present ? `
    <div class="card">
      <div class="section-title">HTML-разметка (Модель 2) — <span style="color:${scoreColor(data.html_assessment.ai_probability)}">${Math.round(data.html_assessment.ai_probability * 100)}%</span></div>
      <div style="margin-bottom:6px;">${esc(data.html_assessment.verdict)}</div>
      <div class="muted">${esc((data.html_assessment.reasons || []).join(" · "))}</div>
    </div>
  ` : "";

  const imagesSection = data.images && data.images.length ? `
    <div class="card">
      <div class="section-title">Изображения (Модель 3 — ${data.images.length} шт.)</div>
      ${data.images.map((im) => `
        <div class="img-row">
          ${im.thumbnail_b64 ? `<img class="img-thumb" src="${im.thumbnail_b64}" alt="${esc(im.filename)}" />` : ""}
          <div>
            <div><strong>${esc(im.filename)}</strong> — <span style="color:${scoreColor(im.ai_probability)};font-weight:600;">${Math.round(im.ai_probability * 100)}% (${esc(im.verdict)})</span></div>
            <div class="muted" style="margin:3px 0 6px;">${im.width}×${im.height} · ${esc(im.content_type)}</div>
            <div style="font-size:13px;">${esc((im.reasons || []).join(" · "))}</div>
          </div>
        </div>
      `).join("")}
    </div>
  ` : "";

  const cleanJson = JSON.parse(JSON.stringify(data));
  if (cleanJson.images) {
    cleanJson.images.forEach((im) => { if (im.thumbnail_b64) im.thumbnail_b64 = "<base64>"; });
  }
  lastJsonText = JSON.stringify(cleanJson, null, 2);
  lastFileId = data.file_id || "analysis";

  const emlTextBlock = !inlineMode ? `
    <div style="margin-top:14px;">
      <div class="legend" style="margin-bottom:8px;">
        <span><span class="swatch" style="background:#fee2e2;border:1px solid #ef4444"></span>ИИ</span>
        <span><span class="swatch" style="background:#dcfce7;border:1px solid #22c55e"></span>Человек</span>
        <span><span class="swatch" style="background:#fca5a5"></span>Маркер ИИ</span>
        <span><span class="swatch" style="background:#86efac"></span>Маркер человека</span>
      </div>
      <div class="text-canvas">${buildHighlightedSpans(data.fragments, data.full_text)}</div>
    </div>
  ` : "";

  area.innerHTML = `
    <div class="card">
      <div class="verdict-row">
        <div>
          <span class="verdict-tag ${data.is_ai_generated ? "ai" : "human"}">${esc(data.verdict)}</span>
          <span class="muted" style="margin-left:10px;">порог ${Math.round(data.threshold * 100)}% · ${data.processing_time_ms} мс</span>
        </div>
        <div class="score-big" style="color:${scoreColor(data.ai_index, data.threshold)}">${pct}% ИИ</div>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct}%;background:${scoreColor(data.ai_index, data.threshold)}"></div>
      </div>
      <div class="submodels">
        <div class="submodel-box"><span>Текст</span><strong>${fmtProb(mb.text_probability)}</strong></div>
        <div class="submodel-box"><span>HTML</span><strong>${fmtProb(mb.html_probability)}</strong></div>
        <div class="submodel-box"><span>Изображения</span><strong>${fmtProb(mb.image_probability)}</strong></div>
      </div>
      <div class="explanation">${esc(data.explanation_ru)}</div>
      ${emlTextBlock}
    </div>

    ${zonesRows ? `
      <div class="card">
        <div class="section-title">Вероятности по зонам письма</div>
        <table class="clean-table">
          <thead><tr><th>Зона</th><th>Границы</th><th>ИИ</th><th>Причина</th></tr></thead>
          <tbody>${zonesRows}</tbody>
        </table>
      </div>
    ` : ""}

    ${htmlSection}
    ${imagesSection}

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <details style="flex:1;">
          <summary>Показать JSON-результат (формат ТЗ)</summary>
          <pre class="json-pre">${esc(lastJsonText)}</pre>
        </details>
        <div class="actions">
          <button class="btn-ghost" onclick="copyLastJson()">Копировать JSON</button>
          <button class="btn-ghost" onclick="downloadLastJson()">Скачать .json</button>
        </div>
      </div>
    </div>
  `;
}

function renderSimpleResult(title, prob, verdict, reasons, extraHtml = "", rawObj = {}) {
  const area = $("#result-area");
  area.classList.remove("hidden");
  const pct = Math.round((prob || 0) * 100);
  const isAi = (prob || 0) >= 0.5;
  lastJsonText = JSON.stringify(rawObj, null, 2);
  lastFileId = title;

  area.innerHTML = `
    <div class="card">
      <div class="verdict-row">
        <div>
          <span class="verdict-tag ${isAi ? "ai" : "human"}">${esc(verdict)}</span>
          <span class="muted" style="margin-left:8px;">${esc(title)}</span>
        </div>
        <div class="score-big" style="color:${scoreColor(prob)}">${pct}% ИИ</div>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct}%;background:${scoreColor(prob)}"></div>
      </div>
      ${extraHtml}
      <ul style="margin:10px 0 0 18px;font-size:13.5px;">
        ${(reasons || []).map((r) => `<li>${esc(r)}</li>`).join("")}
      </ul>
    </div>
  `;
}

window.copyLastJson = () => navigator.clipboard.writeText(lastJsonText);
window.downloadLastJson = () => {
  const blob = new Blob([lastJsonText], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${lastFileId.replace(/\.eml$/i, "")}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
};

// Mode switching
$$(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".mode-btn").forEach((b) => b.classList.remove("active"));
    $$(".mode-pane").forEach((p) => p.classList.remove("active"));
    $("#result-area").classList.add("hidden");
    btn.classList.add("active");
    $(`#mode-${btn.dataset.mode}`).classList.add("active");
  });
});

// Switch back to editing text
function showTextEditor() {
  $("#text-editor-wrap").classList.remove("hidden");
  $("#text-highlighted-wrap").classList.add("hidden");
  $("#btn-edit-text").classList.add("hidden");
  $("#text-input").focus();
}
$("#btn-edit-text").addEventListener("click", showTextEditor);
$("#text-inline-canvas").addEventListener("dblclick", showTextEditor);

// Load demo EML links
async function loadSamples() {
  try {
    const res = await request("/api/samples");
    if (!res) return;
    const samples = await res.json();
    if (!samples.length) return;
    $("#demo-samples").innerHTML =
      `<span>Примеры:</span>` +
      samples.map((s) => `<button class="sample-link" data-id="${s.id}">${esc(s.title)}</button>`).join("");
    $$(".sample-link").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const r = await request(`/api/samples/${btn.dataset.id}/analyze`, { method: "POST" });
        if (r) renderEmailResult(await r.json(), false);
      });
    });
  } catch (_) {
    $("#status").textContent = "Не удалось загрузить примеры";
  }
}

// EML upload
async function sendEml(file) {
  const fd = new FormData();
  fd.append("file", file);
  const r = await request("/api/analyze/eml", { method: "POST", body: fd });
  if (r) renderEmailResult(await r.json(), false);
}
const emlDz = $("#eml-dropzone");
const emlInput = $("#eml-input");
emlDz.addEventListener("click", () => emlInput.click());
emlInput.addEventListener("change", (e) => { if (e.target.files[0]) sendEml(e.target.files[0]); });
emlDz.addEventListener("dragover", (e) => { e.preventDefault(); emlDz.classList.add("dragover"); });
emlDz.addEventListener("dragleave", () => emlDz.classList.remove("dragover"));
emlDz.addEventListener("drop", (e) => {
  e.preventDefault(); emlDz.classList.remove("dragover");
  if (e.dataTransfer.files[0]) sendEml(e.dataTransfer.files[0]);
});

// Text
$("#btn-analyze-text").addEventListener("click", async () => {
  const text = $("#text-input").value.trim();
  const subject = $("#text-subject").value.trim();
  if (!text) return;
  const r = await request("/api/analyze/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ subject, text }),
  });
  if (r) renderEmailResult(await r.json(), true);
});

$("#btn-text-mixed").addEventListener("click", () => {
  showTextEditor();
  $("#text-subject").value = "Правки по проекту";
  $("#text-input").value =
    "Привет! Глянь, пожалуйста, файл во вложении — я там поправил цифры, вроде теперь всё сходится.\n\n" +
    "В современном мире цифровых технологий крайне важно своевременно оптимизировать ключевые бизнес-процессы для достижения устойчивого конкурентного преимущества. Кроме того, наш комплексный подход позволяет существенно сократить операционные издержки.\n\n" +
    "Короче, если что не так, напиши мне в телегу, поправим на ходу.";
  $("#btn-analyze-text").click();
});

// HTML
$("#btn-analyze-html").addEventListener("click", async () => {
  const html = $("#html-input").value.trim();
  if (!html) return;
  const r = await request("/api/analyze/html", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ html }),
  });
  if (!r) return;
  const d = await r.json();
  renderSimpleResult("HTML-разметка", d.ai_probability, d.verdict, d.reasons, "", d);
});

$("#btn-html-ai").addEventListener("click", () => {
  $("#html-input").value = `<!DOCTYPE html>
<html lang="ru">
<head><style>.email-container{max-width:600px;margin:0 auto;}.cta-button{background:#2563eb;color:#fff;padding:12px 24px;}</style></head>
<body>
  <!-- Header Section -->
  <div class="email-container">
    <!-- Main Content -->
    <div class="main-content"><p>Комплексное решение для вашей компании.</p><a class="cta-button" href="#">Подробнее</a></div>
    <!-- Footer Section -->
    <div class="footer-text"><p>© 2026</p></div>
  </div>
</body></html>`;
  $("#btn-analyze-html").click();
});

$("#btn-html-esp").addEventListener("click", () => {
  $("#html-input").value = `<html xmlns:v="urn:schemas-microsoft-com:vml"><body style="mso-line-height-rule:exactly;"><table width="600"><tr><td>Скидка 30% по промокоду</td></tr><tr><td><a href="https://shop.ru/?utm_source=email">Каталог</a> · <a href="https://shop.ru/unsubscribe">Отписаться</a></td></tr></table></body></html>`;
  $("#btn-analyze-html").click();
});

// Image
async function sendImg(file) {
  const fd = new FormData();
  fd.append("file", file);
  const r = await request("/api/analyze/image", { method: "POST", body: fd });
  if (!r) return;
  const im = await r.json();
  const extra = im.thumbnail_b64
    ? `<div style="display:flex;gap:14px;align-items:center;margin:10px 0;"><img class="img-thumb" src="${im.thumbnail_b64}" /><div class="muted">${esc(im.filename)} · ${im.width}×${im.height} · EXIF камеры: ${im.metadata_flags?.camera_exif_present ? "да" : "нет"} · C2PA: ${im.metadata_flags?.c2pa_detected ? "да" : "нет"}</div></div>`
    : "";
  renderSimpleResult("Изображение", im.ai_probability, im.verdict, im.reasons, extra, im);
}
const imgDz = $("#img-dropzone");
const imgInput = $("#img-input");
imgDz.addEventListener("click", () => imgInput.click());
imgInput.addEventListener("change", (e) => { if (e.target.files[0]) sendImg(e.target.files[0]); });
imgDz.addEventListener("dragover", (e) => { e.preventDefault(); imgDz.classList.add("dragover"); });
imgDz.addEventListener("dragleave", () => imgDz.classList.remove("dragover"));
imgDz.addEventListener("drop", (e) => {
  e.preventDefault(); imgDz.classList.remove("dragover");
  if (e.dataTransfer.files[0]) sendImg(e.dataTransfer.files[0]);
});

loadSamples();
