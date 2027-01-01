"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("generate");
const submit = byId("submit");
const temperature = byId("temperature");
let last = null;

function probabilityRow(label, probability, greedyChoice = false) {
  const row = document.createElement("div");
  row.className = "probability";
  const name = document.createElement("code");
  name.textContent = label;
  const bar = document.createElement("meter");
  bar.min = 0;
  bar.max = 1;
  bar.value = probability;
  bar.setAttribute("aria-label", label);
  const value = document.createElement("span");
  value.textContent = (100 * probability).toFixed(1) + "%";
  if (greedyChoice) {
    const marker = document.createElement("small");
    marker.className = "greedy-choice";
    marker.textContent = "Greedy pick";
    name.append(marker);
  }
  row.append(name, bar, value);
  return row;
}

function showDistribution() {
  const t = Number(temperature.value);
  byId("temperature-value").textContent = t === 0 ? "0 · Greedy" : t.toFixed(2);
  byId("top-p").disabled = t === 0;
  if (!last) return;

  const logits = last.first_logits;
  const max = logits.reduce((highest, value) => Math.max(highest, value), -Infinity);
  const greedy = logits.indexOf(max);
  const distributionTemperature = t === 0 ? 1 : t;
  const weights = logits.map((value) => Math.exp((value - max) / distributionTemperature));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  let topMass = 0;
  const rows = last.candidates.map((candidate) => {
    const probability = weights[candidate.id] / total;
    topMass += probability;
    return probabilityRow(candidate.label, probability, t === 0 && candidate.id === greedy);
  });
  rows.push(probabilityRow("Other tokens", Math.max(0, 1 - topMass)));
  byId("probabilities").replaceChildren(...rows);
  byId("inspector-empty").hidden = true;
  const mode = byId("inspector-mode");
  mode.hidden = false;
  mode.textContent = t === 0
    ? "Model probabilities at temperature 1. Greedy picks the highest-scoring token."
    : "Temperature " + t.toFixed(2) + " preview";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  submit.textContent = "Generating…";
  const error = byId("error");
  error.hidden = true;
  try {
    const response = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: byId("prompt").value,
        max_new_tokens: Number(byId("tokens").value),
        temperature: Number(temperature.value),
        top_p: Number(byId("top-p").value),
        cache: byId("cache").checked,
      }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = typeof result.detail === "string" ? result.detail : "Check the opening and generation settings.";
      throw new Error(detail);
    }
    last = result;
    byId("completion").textContent = result.text || "The model ended the story immediately.";
    byId("token-count").textContent = result.generated_tokens;
    byId("latency").textContent = result.first_token_ms.toFixed(2) + " ms";
    byId("speed").textContent = result.decode_tokens_per_second === null
      ? "—" : result.decode_tokens_per_second.toFixed(1) + " tokens/s";
    byId("metrics").hidden = false;
    const picked = result.candidates.find((item) => item.id === result.selected_first_id);
    byId("selected").textContent = "First token ID " + result.selected_first_id + (picked ? " · " + picked.label : "");
    showDistribution();
  } catch (failure) {
    error.textContent = failure.message;
    error.hidden = false;
  } finally {
    submit.disabled = false;
    submit.textContent = "Generate story";
  }
});

temperature.addEventListener("input", showDistribution);
byId("top-p").addEventListener("input", () => {
  byId("top-p-value").textContent = Number(byId("top-p").value).toFixed(2);
});
byId("tokens").addEventListener("input", () => {
  byId("tokens-value").textContent = byId("tokens").value;
});
showDistribution();
fetch("/health").then((response) => response.json()).then((health) => {
  byId("health").textContent = health.ready
    ? health.device.toUpperCase() + " · " + health.revision : "Model bundle unavailable";
  submit.disabled = !health.ready;
}).catch(() => {
  byId("health").textContent = "Could not reach the local service";
});
