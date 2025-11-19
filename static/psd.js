const fileSelect = document.getElementById("psd-file");
const segmentSelect = document.getElementById("psd-segment");
const loadButton = document.getElementById("psd-load");
const statusText = document.getElementById("psd-status");
const plotEl = document.getElementById("psd-plot");
const summaryEl = document.getElementById("psd-summary");
const epochControls = document.getElementById("psd-epoch-controls");
const epochSlider = document.getElementById("psd-epoch-slider");
const epochLabel = document.getElementById("psd-epoch-label");
const prevEpochButton = document.getElementById("psd-prev-epoch");
const nextEpochButton = document.getElementById("psd-next-epoch");

const filterHpInput = document.getElementById("psd-hp");
const filterLpInput = document.getElementById("psd-lp");
const filterNotchBaseInput = document.getElementById("psd-notch-base");
const filterNotchHarmonicsInput = document.getElementById("psd-notch-harmonics");
const filterNotchQInput = document.getElementById("psd-notch-q");
const filterOrderInput = document.getElementById("psd-order");

const epochState = { index: 0, count: 1 };
const channelLegend = document.getElementById("psd-channel-legend");
const legendList = document.getElementById("psd-legend-list");
const selectAllButton = document.getElementById("psd-select-all");
const deselectAllButton = document.getElementById("psd-deselect-all");
const channelVisibility = new Map();
let visibilityKey = null;
let lastChannelNames = [];

function ensureVisibilityKey(key) {
  if (visibilityKey !== key) {
    channelVisibility.clear();
    visibilityKey = key;
  }
}

function parseNumericInput(input, { integer = false } = {}) {
  if (!input) {
    return undefined;
  }
  const raw = input.value?.trim();
  if (!raw) {
    return undefined;
  }
  const value = integer ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
  if (!Number.isFinite(value)) {
    console.warn("Ignoring non-numeric input", input.id, raw);
    return undefined;
  }
  return value;
}

function collectFilterParams() {
  const params = {};
  const hp = parseNumericInput(filterHpInput);
  if (hp !== undefined) params.hp = hp;
  const lp = parseNumericInput(filterLpInput);
  if (lp !== undefined) params.lp = lp;
  const notchBase = parseNumericInput(filterNotchBaseInput);
  if (notchBase !== undefined) params.notchBase = notchBase;
  const notchHarmonics = parseNumericInput(filterNotchHarmonicsInput, {
    integer: true,
  });
  if (notchHarmonics !== undefined) params.notchHarmonics = notchHarmonics;
  const notchQ = parseNumericInput(filterNotchQInput);
  if (notchQ !== undefined) params.notchQ = notchQ;
  const order = parseNumericInput(filterOrderInput, { integer: true });
  if (order !== undefined) params.order = order;
  return params;
}

function initializeFilters() {
  const defaults = window.PSD_CONFIG?.filters || {};
  if (filterHpInput) filterHpInput.value = defaults.hp ?? "";
  if (filterLpInput) filterLpInput.value = defaults.lp ?? "";
  if (filterNotchBaseInput) filterNotchBaseInput.value = defaults.notchBase ?? "";
  if (filterNotchHarmonicsInput)
    filterNotchHarmonicsInput.value = defaults.notchHarmonics ?? "";
  if (filterNotchQInput) filterNotchQInput.value = defaults.notchQ ?? "";
  if (filterOrderInput) filterOrderInput.value = defaults.order ?? "";
}

async function fetchPsd(params) {
  const response = await fetch(`/psd/data?${params.toString()}`);
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || "Failed to load PSD data.");
  }
  return response.json();
}

function updateSegments(segments, active) {
  if (!segmentSelect) return;
  segmentSelect.innerHTML = "";
  if (!segments || segments.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No segments";
    segmentSelect.appendChild(opt);
    segmentSelect.disabled = true;
    return;
  }
  segmentSelect.disabled = false;
  segments.forEach((segment) => {
    const opt = document.createElement("option");
    opt.value = segment;
    opt.textContent = segment;
    segmentSelect.appendChild(opt);
  });
  segmentSelect.value =
    active && segments.includes(active) ? active : segments[0];
}

function buildLegend(channels, key) {
  if (!channelLegend || !legendList) return;

  ensureVisibilityKey(key);
  legendList.innerHTML = "";
  lastChannelNames = channels.map((ch) => ch.name);

  channels.forEach((channel, idx) => {
    const isVisible = channelVisibility.has(channel.name)
      ? channelVisibility.get(channel.name)
      : true;
    channelVisibility.set(channel.name, isVisible);

    const item = document.createElement("label");
    item.className = "legend-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = isVisible;
    checkbox.dataset.traceIndex = String(idx);

    const span = document.createElement("span");
    span.textContent = channel.name;

    checkbox.addEventListener("change", (event) => {
      const traceIndex = Number(event.target.dataset.traceIndex);
      const visible = event.target.checked;
      channelVisibility.set(channel.name, visible);
      updatePlotVisibility(traceIndex, visible);
    });

    item.appendChild(checkbox);
    item.appendChild(span);
    legendList.appendChild(item);
  });
}

function updateEpochControls(payload) {
  if (!epochControls || !epochSlider || !epochLabel) return;
  const count = payload.epochCount || 1;
  const idx = payload.epoch || 0;
  epochState.count = count;
  epochState.index = Math.min(Math.max(idx, 0), count - 1);
  if (count > 1) {
    epochControls.hidden = false;
    epochSlider.min = "1";
    epochSlider.max = String(count);
    epochSlider.value = String(epochState.index + 1);
    epochLabel.textContent = `Epoch ${epochState.index + 1} / ${count}`;
    if (prevEpochButton) prevEpochButton.disabled = epochState.index === 0;
    if (nextEpochButton)
      nextEpochButton.disabled = epochState.index >= count - 1;
  } else {
    epochControls.hidden = true;
  }
}

function renderSummary(payload) {
  if (!summaryEl) return;
  const datasetLabel = payload.segmentLabel || payload.segment;
  const channelCount = payload.channels?.length || 0;
  const filterParts = [
    payload.filters?.hp != null ? `HP ${payload.filters.hp} Hz` : "HP off",
    payload.filters?.lp != null ? `LP ${payload.filters.lp} Hz` : "LP off",
    payload.filters?.notchBase != null && payload.filters?.notchHarmonics
      ? `Notch ${payload.filters.notchBase} Hz ×${payload.filters.notchHarmonics}`
      : "Notch off",
    payload.filters?.order != null ? `Order ${payload.filters.order}` : "",
  ].filter(Boolean);
  summaryEl.innerHTML = `
    <p><strong>File:</strong> ${payload.file} · <strong>Segment:</strong> ${datasetLabel} · <strong>Channels:</strong> ${channelCount} · <strong>Epoch:</strong> ${epochState.index + 1} / ${epochState.count}</p>
    <p><strong>Samples:</strong> ${payload.samplesPerEpoch} @ ${payload.sampleRate} Hz · <strong>Filters:</strong> ${filterParts.join(" · ")}</p>
  `;
}

function renderPlot(payload) {
  if (!plotEl) return;
  const traces = payload.channels.map((channel, idx) => ({
    type: "scatter",
    mode: "lines",
    x: payload.frequencies,
    y: channel.values,
    name: channel.name,
    visible: channelVisibility.get(channel.name) ? true : "legendonly",
  }));
  const layout = {
    title: `${payload.segmentLabel || payload.segment}`,
    xaxis: { title: "Frequency (Hz)", range: [0, 60] },
    yaxis: { title: "Power (μV²/Hz)" },
    margin: { t: 50, r: 20, b: 60, l: 70 },
  };
  Plotly.react(plotEl, traces, layout, {
    responsive: true,
    displaylogo: false,
  });
}

function updatePlotVisibility(traceIndex, visible) {
  if (!plotEl || !plotEl.data) return;
  Plotly.restyle(
    plotEl,
    { visible: visible ? true : "legendonly" },
    [traceIndex],
  );
}

async function loadPsd() {
  const file = fileSelect?.value;
  if (!file) {
    statusText.textContent = "Select a file.";
    return;
  }
  const segment =
    segmentSelect && !segmentSelect.disabled ? segmentSelect.value : "";
  const epoch =
    epochControls && !epochControls.hidden ? epochState.index : undefined;

  const params = new URLSearchParams({
    file,
  });
  if (segment) params.append("segment", segment);
  if (Number.isInteger(epoch)) params.append("epoch", String(epoch));
  const filterParams = collectFilterParams();
  Object.entries(filterParams).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      params.append(key, String(value));
    }
  });

  statusText.textContent = "Loading PSD ...";
  try {
    const payload = await fetchPsd(params);
    updateSegments(payload.segments, payload.segment);
    buildLegend(payload.channels, `${payload.file}:${payload.segment}`);
    updateEpochControls(payload);
    renderSummary(payload);
    renderPlot(payload);
    const channelCount = payload.channels?.length || 0;
    statusText.textContent = `PSD loaded · ${channelCount} channels · Epoch ${epochState.index + 1}/${epochState.count}`;
  } catch (error) {
    console.error(error);
    statusText.textContent = error.message;
    if (plotEl) {
      Plotly.purge(plotEl);
    }
  }
}

if (loadButton) {
  loadButton.addEventListener("click", () => loadPsd());
}

if (fileSelect) {
  fileSelect.addEventListener("change", () => {
    epochState.index = 0;
    loadPsd();
  });
}

if (segmentSelect) {
  segmentSelect.addEventListener("change", () => {
    epochState.index = 0;
    loadPsd();
  });
}

if (epochSlider) {
  epochSlider.addEventListener("input", (event) => {
    const value = Number(event.target.value) || 1;
    if (epochLabel) epochLabel.textContent = `Epoch ${value} / ${epochState.count}`;
  });
  epochSlider.addEventListener("change", (event) => {
    const value = Number(event.target.value) || 1;
    epochState.index = Math.min(Math.max(value - 1, 0), epochState.count - 1);
    loadPsd();
  });
}

if (prevEpochButton) {
  prevEpochButton.addEventListener("click", () => {
    if (epochState.index <= 0) return;
    epochState.index -= 1;
    if (epochSlider) epochSlider.value = String(epochState.index + 1);
    loadPsd();
  });
}

if (nextEpochButton) {
  nextEpochButton.addEventListener("click", () => {
    if (epochState.index >= epochState.count - 1) return;
    epochState.index += 1;
    if (epochSlider) epochSlider.value = String(epochState.index + 1);
    loadPsd();
  });
}

if (selectAllButton) {
  selectAllButton.addEventListener("click", () => {
    lastChannelNames.forEach((name, idx) => {
      channelVisibility.set(name, true);
      updatePlotVisibility(idx, true);
    });
    if (legendList) {
      legendList
        .querySelectorAll("input[type='checkbox']")
        .forEach((checkbox) => (checkbox.checked = true));
    }
  });
}

if (deselectAllButton) {
  deselectAllButton.addEventListener("click", () => {
    lastChannelNames.forEach((name, idx) => {
      channelVisibility.set(name, false);
      updatePlotVisibility(idx, false);
    });
    if (legendList) {
      legendList
        .querySelectorAll("input[type='checkbox']")
        .forEach((checkbox) => (checkbox.checked = false));
    }
  });
}

initializeFilters();
loadPsd();
