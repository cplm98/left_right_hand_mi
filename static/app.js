const select = document.getElementById("file-select");
const segmentSelect = document.getElementById("segment-select");
const loadButton = document.getElementById("load-button");
const statusText = document.getElementById("status");
const plotSection = document.getElementById("plot");
const plotArea = document.getElementById("plot-area");
const fullscreenButton = document.getElementById("fullscreen");
const legendContainer = document.getElementById("channel-legend");
const legendList = document.getElementById("legend-list");
const selectAllButton = document.getElementById("select-all");
const deselectAllButton = document.getElementById("deselect-all");
const epochControls = document.getElementById("epoch-controls");
const epochSlider = document.getElementById("epoch-slider");
const epochLabel = document.getElementById("epoch-label");
const prevEpochButton = document.getElementById("prev-epoch");
const nextEpochButton = document.getElementById("next-epoch");
const segmentNote = document.getElementById("segment-note");

let traceVisibility = [];
let lastChannelNames = [];
const channelVisibility = new Map();
let visibilityKey = null;

const epochState = {
  index: 0,
  count: 1,
};

function ensureVisibilityKey(key) {
  if (visibilityKey !== key) {
    channelVisibility.clear();
    visibilityKey = key;
  }
}

async function fetchChannels(filename, segment, epoch) {
  const params = new URLSearchParams({ file: filename });
  if (segment) {
    params.append("segment", segment);
  }
  if (Number.isInteger(epoch)) {
    params.append("epoch", String(epoch));
  }
  const response = await fetch(`/data?${params.toString()}`);
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Failed to load ${filename}`);
  }
  return response.json();
}

function updateSegments(segments, activeSegment) {
  if (!segmentSelect) {
    return;
  }

  segmentSelect.innerHTML = "";
  if (!segments || segments.length === 0) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No segments found";
    segmentSelect.appendChild(option);
    segmentSelect.disabled = true;
    return;
  }

  segmentSelect.disabled = false;
  segments.forEach((segment) => {
    const option = document.createElement("option");
    option.value = segment;
    option.textContent = segment;
    segmentSelect.appendChild(option);
  });
  segmentSelect.value =
    activeSegment && segments.includes(activeSegment)
      ? activeSegment
      : segments[0];
}

function updateEpochControls(payload) {
  if (!epochControls || !epochSlider || !epochLabel) {
    return;
  }

  const epochCount = payload.epochCount || 1;
  const epochIndex = payload.epoch || 0;
  epochState.count = epochCount;
  epochState.index = Math.min(Math.max(epochIndex, 0), epochCount - 1);

  if (epochCount > 1) {
    epochControls.hidden = false;
    epochSlider.disabled = false;
    epochSlider.min = "1";
    epochSlider.max = String(epochCount);
    epochSlider.value = String(epochState.index + 1);
    epochLabel.textContent = `Epoch ${epochState.index + 1} / ${epochCount}`;
    if (prevEpochButton) {
      prevEpochButton.disabled = epochState.index === 0;
    }
    if (nextEpochButton) {
      nextEpochButton.disabled = epochState.index >= epochCount - 1;
    }
  } else {
    epochControls.hidden = true;
  }
}

function buildLegend(payload, channelNames) {
  if (!legendContainer || !legendList) {
    return;
  }

  legendList.innerHTML = "";
  traceVisibility = payload.channels.map(() => true);

  payload.channels.forEach((channel, idx) => {
    const name = channelNames[idx];
    const visible = channelVisibility.has(name)
      ? channelVisibility.get(name)
      : true;
    traceVisibility[idx] = visible;

    const item = document.createElement("label");
    item.className = "legend-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = visible;
    checkbox.dataset.traceIndex = String(idx);

    const span = document.createElement("span");
    span.textContent = channel.name;

    checkbox.addEventListener("change", (event) => {
      const target = event.target;
      const traceIndex = Number(target.dataset.traceIndex);
      const isVisible = target.checked;
      traceVisibility[traceIndex] = isVisible;
      channelVisibility.set(name, isVisible);
      if (plotArea && plotArea.data) {
        Plotly.restyle(plotArea, { visible: isVisible ? true : "legendonly" }, [
          traceIndex,
        ]);
      }
    });

    item.appendChild(checkbox);
    item.appendChild(span);
    legendList.appendChild(item);
  });
}

async function renderPlot(payload) {
  if (!plotArea) {
    return;
  }

  const channelNames = payload.channels.map(
    (channel, idx) => channel.name || `Channel ${idx + 1}`,
  );
  lastChannelNames = channelNames;

  const xLabel = payload.sampleRate
    ? `Time (s) @ ${payload.sampleRate} Hz`
    : "Sample index";
  const timeAxis =
    payload.sampleRate && Array.isArray(payload.time)
      ? payload.time.map((x) => x / payload.sampleRate)
      : payload.time;

  const traces = payload.channels.map((channel, idx) => {
    const name = channelNames[idx];
    const visible = channelVisibility.has(name)
      ? channelVisibility.get(name)
      : true;
    traceVisibility[idx] = visible;
    return {
      x: timeAxis,
      y: channel.values,
      mode: "lines",
      name: channel.name,
      visible: visible ? true : "legendonly",
    };
  });

  const layout = {
    title: `${payload.segment} · ${payload.file}`,
    xaxis: { title: xLabel },
    yaxis: { title: "Amplitude" },
    margin: { t: 50, r: 20, b: 50, l: 50 },
    showlegend: false,
    autosize: true,
  };

  await Plotly.react(plotArea, traces, layout, {
    responsive: true,
    displaylogo: false,
  });

  buildLegend(payload, channelNames);
  Plotly.Plots.resize(plotArea);
}

async function loadSelectedFile() {
  const filename = select?.value;
  if (!filename) {
    statusText.textContent = "No file selected.";
    return;
  }

  const segment =
    segmentSelect && !segmentSelect.disabled ? segmentSelect.value : undefined;
  const epoch =
    epochControls && !epochControls.hidden ? epochState.index : undefined;

  statusText.textContent = `Loading ${filename}${
    segment ? ` (${segment})` : ""
  }${epoch !== undefined ? ` · Epoch ${epoch + 1}` : ""} ...`;
  try {
    const payload = await fetchChannels(filename, segment, epoch);
    ensureVisibilityKey(`${payload.file}:${payload.segment}`);
    updateSegments(payload.segments, payload.segment);
    updateEpochControls(payload);
    if (segmentNote) {
      segmentNote.textContent = payload.segmentLabel
        ? `Segment label: ${payload.segmentLabel}`
        : "";
    }
    await renderPlot(payload);
    const segmentLabel = payload.segment ?? "segment";
    const rateText = payload.sampleRate ? ` @ ${payload.sampleRate} Hz` : "";
    const channelSummary =
      payload.channelCount === payload.availableChannels ||
      payload.availableChannels == null
        ? `${payload.channelCount} channels`
        : `${payload.channelCount}/${payload.availableChannels} channels`;
    const epochSummary =
      payload.epochCount && payload.epochCount > 1
        ? ` • Epoch ${epochState.index + 1} / ${epochState.count}`
        : "";
    statusText.textContent = `Showing ${filename} • ${segmentLabel} (${channelSummary}, ${payload.time.length} samples${rateText})${epochSummary}.`;
  } catch (error) {
    console.error(error);
    statusText.textContent = error.message;
    if (plotArea) {
      Plotly.purge(plotArea);
    }
  }
}

function setAllTraces(visible) {
  if (!legendList) {
    return;
  }
  const checkboxes = legendList.querySelectorAll("input[type='checkbox']");
  checkboxes.forEach((checkbox) => {
    const traceIndex = Number(checkbox.dataset.traceIndex);
    if (traceVisibility[traceIndex] === visible) {
      return;
    }
    checkbox.checked = visible;
    traceVisibility[traceIndex] = visible;
  });
  lastChannelNames.forEach((name) => channelVisibility.set(name, visible));
  if (plotArea && plotArea.data) {
    const flag = visible ? true : "legendonly";
    const indices = traceVisibility.map((_, idx) => idx);
    Plotly.restyle(plotArea, { visible: flag }, indices);
  }
}

if (loadButton) {
  loadButton.addEventListener("click", loadSelectedFile);
}

if (selectAllButton) {
  selectAllButton.addEventListener("click", () => setAllTraces(true));
}

if (deselectAllButton) {
  deselectAllButton.addEventListener("click", () => setAllTraces(false));
}

if (select) {
  select.addEventListener("change", () => {
    epochState.index = 0;
    loadSelectedFile();
  });
}

if (segmentSelect) {
  segmentSelect.addEventListener("change", () => {
    epochState.index = 0;
    loadSelectedFile();
  });
}

if (select && select.options.length > 0) {
  loadSelectedFile();
}

if (epochSlider) {
  epochSlider.addEventListener("input", (event) => {
    const value = Number(event.target.value) || 1;
    if (epochLabel) {
      epochLabel.textContent = `Epoch ${value} / ${epochState.count}`;
    }
  });
  epochSlider.addEventListener("change", (event) => {
    const value = Number(event.target.value) || 1;
    epochState.index = Math.min(Math.max(value - 1, 0), epochState.count - 1);
    loadSelectedFile();
  });
}

if (prevEpochButton) {
  prevEpochButton.addEventListener("click", () => {
    if (epochState.index <= 0) {
      return;
    }
    epochState.index -= 1;
    if (epochSlider) {
      epochSlider.value = String(epochState.index + 1);
    }
    loadSelectedFile();
  });
}

if (nextEpochButton) {
  nextEpochButton.addEventListener("click", () => {
    if (epochState.index >= epochState.count - 1) {
      return;
    }
    epochState.index += 1;
    if (epochSlider) {
      epochSlider.value = String(epochState.index + 1);
    }
    loadSelectedFile();
  });
}

function toggleFullscreen() {
  if (!plotSection) {
    return;
  }
  const fullscreenElement = document.fullscreenElement;
  if (!fullscreenElement) {
    plotSection.requestFullscreen?.().catch((error) => {
      console.error("Failed to enter fullscreen:", error);
    });
  } else {
    document.exitFullscreen?.().catch((error) => {
      console.error("Failed to exit fullscreen:", error);
    });
  }
}

if (fullscreenButton) {
  fullscreenButton.addEventListener("click", toggleFullscreen);
}

document.addEventListener("fullscreenchange", () => {
  if (!fullscreenButton) {
    return;
  }
  if (document.fullscreenElement) {
    fullscreenButton.textContent = "Exit fullscreen";
    if (plotArea) {
      Plotly.Plots.resize(plotArea);
    }
  } else {
    fullscreenButton.textContent = "Fullscreen";
    if (plotArea) {
      Plotly.Plots.resize(plotArea);
    }
  }
});

window.addEventListener("resize", () => {
  if (plotArea) {
    Plotly.Plots.resize(plotArea);
  }
});
