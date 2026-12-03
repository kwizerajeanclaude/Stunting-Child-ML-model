const $ = (id) => document.getElementById(id);
let FEATURES = [];

function fieldHTML(f) {
  const opts = f.options.map(o =>
    `<option value="${o.value}"${o.value === f.default ? " selected" : ""}>${o.label}</option>`).join("");
  return `<div class="field"><label for="f-${f.name}">${f.label}<span class="code">${f.name}</span></label>
    <select id="f-${f.name}" name="${f.name}">${opts}</select></div>`;
}

function render(data) {
  FEATURES = data.features.filter(f => !f.constant);   // constant columns stay at their only value
  $("key-fields").innerHTML = FEATURES.filter(f => f.key).map(fieldHTML).join("");
  $("groups").innerHTML = data.group_order.map(g => {
    const fs = FEATURES.filter(f => f.group === g && !f.key);
    if (!fs.length) return "";
    return `<details class="group"><summary><span>${g}<span class="count">${fs.length} fields</span></span></summary>
      <div class="grid">${fs.map(fieldHTML).join("")}</div></details>`;
  }).join("");
}

function showError(msg) {
  const el = $("error");
  el.textContent = msg; el.hidden = false;
  clearTimeout(showError.t); showError.t = setTimeout(() => (el.hidden = true), 5000);
}

function showResult(r) {
  $("result-empty").hidden = true; $("result-body").hidden = false;
  const pct = r.probability_stunted * 100;
  $("prob").textContent = pct.toFixed(1) + "%";
  const v = $("verdict");
  v.className = "verdict " + r.risk_level;
  v.textContent = `${r.risk_level} risk · ${r.label}`;
  const color = getComputedStyle(document.documentElement)
    .getPropertyValue({ Low: "--low", Moderate: "--mid", High: "--high" }[r.risk_level]);
  $("fill").style.width = pct + "%";
  $("fill").style.background = color;
  $("mark").style.left = (r.threshold * 100) + "%";
  $("explain").textContent = r.prediction
    ? `Above the decision threshold of ${(r.threshold * 100).toFixed(1)}%. Refer the child for height-for-age measurement and nutrition follow-up.`
    : `Below the decision threshold of ${(r.threshold * 100).toFixed(1)}%. Keep up routine growth monitoring.`;
}

async function predict(e) {
  e.preventDefault();
  const body = {};
  FEATURES.forEach(f => { body[f.name] = Number($("f-" + f.name).value); });
  const btn = $("submit");
  btn.disabled = true; btn.textContent = "Estimating…";
  try {
    const res = await fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    showResult(data);
    if (window.innerWidth <= 860) $("result").scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    showError("Prediction failed: " + err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Estimate risk";
  }
}

function reset() {
  FEATURES.forEach(f => { $("f-" + f.name).value = String(f.default); });
  $("result-empty").hidden = false; $("result-body").hidden = true;
}

function toggleAll() {
  const groups = [...document.querySelectorAll("details.group")];
  const open = !groups.every(d => d.open);
  groups.forEach(d => (d.open = open));
  $("toggle-all").textContent = open ? "Hide all" : "Show all";
}

async function init() {
  try {
    const [feat, info] = await Promise.all([
      fetch("/api/features").then(r => r.json()),
      fetch("/api/model-info").then(r => r.json()),
    ]);
    render(feat);
    const m = info.test_metrics, p = (x) => (x * 100).toFixed(1) + "%";
    $("model-info").innerHTML = `
      <dt>Model</dt><dd>Stacking ensemble</dd>
      <dt>Test ROC AUC</dt><dd>${m.roc_auc.toFixed(3)}</dd>
      <dt>Recall (sensitivity)</dt><dd>${p(m.recall)}</dd>
      <dt>Precision</dt><dd>${p(m.precision)}</dd>
      <dt>Accuracy</dt><dd>${p(m.accuracy)}</dd>
      <dt>Decision threshold</dt><dd>${p(info.threshold)}</dd>`;
  } catch (err) {
    showError("Could not reach the API. Is it running? " + err.message);
  }
}

$("form").addEventListener("submit", predict);
$("reset").addEventListener("click", reset);
$("toggle-all").addEventListener("click", toggleAll);
init();
