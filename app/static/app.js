(() => {
  const state = {
    inputFile: null,
    inputPreviewUrl: null,
    result: null,
    activeView: "split",
    engine: null,
    busy: false,
    splitPct: 50,
    ws: null,
    streamTimer: null,
  };

  const els = {
    badgeMode: document.getElementById("badge-mode"),
    badgeDevice: document.getElementById("badge-device"),
    badgeRes: document.getElementById("badge-res"),
    demoBanner: document.getElementById("demo-banner"),
    errorToast: document.getElementById("error-toast"),
    errorText: document.getElementById("error-text"),
    errorClose: document.getElementById("error-close"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    fileMeta: document.getElementById("file-meta"),
    btnSample: document.getElementById("btn-sample"),
    optSynthSmoke: document.getElementById("opt-synth-smoke"),
    optResolution: document.getElementById("opt-resolution"),
    optFormat: document.getElementById("opt-format"),
    optPreserveAspect: document.getElementById("opt-preserve-aspect"),
    btnDesmoke: document.getElementById("btn-desmoke"),
    btnDesmokeLabel: document.getElementById("btn-desmoke-label"),

    infoVariant: document.getElementById("info-variant"),
    infoParams: document.getElementById("info-params"),
    infoCkptName: document.getElementById("info-ckpt-name"),
    ckptSelect: document.getElementById("ckpt-select"),
    btnRefreshCkpts: document.getElementById("btn-refresh-ckpts"),
    btnLoadSelected: document.getElementById("btn-load-selected"),
    ckptUpload: document.getElementById("ckpt-upload"),
    btnResetDemo: document.getElementById("btn-reset-demo"),

    tabs: Array.from(document.querySelectorAll(".tab")),
    btnDlClean: document.getElementById("btn-dl-clean"),
    btnDlSmoke: document.getElementById("btn-dl-smoke"),
    emptyState: document.getElementById("empty-state"),
    viewSplit: document.getElementById("view-split"),
    splitFrame: document.getElementById("split-frame"),
    splitBefore: document.getElementById("split-before"),
    splitAfter: document.getElementById("split-after"),
    splitAfterLabel: document.getElementById("split-after-label"),
    splitDivider: document.getElementById("split-divider"),
    splitRange: document.getElementById("split-range"),
    splitReadout: document.getElementById("split-readout"),
    btnSplitReset: document.getElementById("btn-split-reset"),
    viewSide: document.getElementById("view-side"),
    sideBefore: document.getElementById("side-before"),
    sideAfter: document.getElementById("side-after"),
    sideAfterLabel: document.getElementById("side-after-label"),
    viewSingle: document.getElementById("view-single"),
    singleImg: document.getElementById("single-img"),
    processingOverlay: document.getElementById("processing-overlay"),

    mTotal: document.getElementById("m-total"),
    mInf: document.getElementById("m-inf"),
    mPrepost: document.getElementById("m-prepost"),
    mFps: document.getElementById("m-fps"),
    mSmoke: document.getElementById("m-smoke"),
    mDims: document.getElementById("m-dims"),

    streamBadge: document.getElementById("stream-badge"),
    streamMode: document.getElementById("stream-mode"),
    streamSeq: document.getElementById("stream-seq"),
    streamState: document.getElementById("stream-state"),
    btnStreamStart: document.getElementById("btn-stream-start"),
    btnStreamSend: document.getElementById("btn-stream-send"),
    btnStreamStop: document.getElementById("btn-stream-stop"),
  };

  function showError(msg) {
    els.errorText.textContent = msg;
    els.errorToast.classList.remove("hidden");
  }

  function clearError() {
    els.errorToast.classList.add("hidden");
    els.errorText.textContent = "";
  }

  function setBusy(isBusy, label) {
    state.busy = isBusy;
    els.btnDesmoke.disabled = isBusy || !state.inputFile;
    els.btnSample.disabled = isBusy;
    els.btnLoadSelected.disabled = isBusy || !els.ckptSelect.value;
    els.btnResetDemo.disabled = isBusy;
    els.processingOverlay.classList.toggle("hidden", !isBusy);
    if (label) {
      els.btnDesmokeLabel.textContent = label;
    } else {
      els.btnDesmokeLabel.textContent = isBusy ? "Processing..." : "De-Smoke Image";
    }
  }

  function updateEngineUI(engine) {
    if (!engine) return;
    state.engine = engine;
    const isTrained = engine.mode === "trained";

    els.badgeMode.textContent = isTrained ? "Trained Checkpoint" : "Demo Mode (Untrained)";
    els.badgeMode.className = `badge ${isTrained ? "badge-ok" : "badge-warn"}`;
    els.demoBanner.classList.toggle("hidden", isTrained);
    if (els.splitAfterLabel) {
      els.splitAfterLabel.textContent = isTrained ? "Output (De-Smoked J)" : "Output (Untrained Demo)";
    }
    if (els.sideAfterLabel) {
      els.sideAfterLabel.textContent = isTrained ? "De-Smoked Output (J)" : "De-Smoked Output (Untrained Demo)";
    }

    els.badgeDevice.textContent = engine.device.toUpperCase();
    els.badgeRes.textContent = `${engine.img_h}×${engine.img_w}`;

    els.infoVariant.textContent = engine.model_variant;
    els.infoParams.textContent = `${engine.parameters_m} M`;
    els.infoCkptName.textContent = engine.checkpoint_name || "None (Untrained)";
    els.infoCkptName.title = engine.checkpoint_path || "No checkpoint loaded";

    const fixedStandalone = isTrained && engine.model_variant === "standalone";
    Array.from(els.optResolution.options).forEach((opt) => {
      if (opt.value !== "native") {
        opt.disabled = fixedStandalone;
      }
    });
    if (fixedStandalone) {
      els.optResolution.value = "native";
      els.optResolution.title = "Standalone checkpoints require their native training resolution.";
    } else {
      els.optResolution.title = "";
    }

    renderCheckpointSelect(engine.available_checkpoints || [], engine.checkpoint_path);
  }

  function renderCheckpointSelect(checkpoints, activePath) {
    els.ckptSelect.innerHTML = "";
    if (!checkpoints.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No .pt checkpoints found";
      els.ckptSelect.appendChild(opt);
      els.btnLoadSelected.disabled = true;
      return;
    }
    checkpoints.forEach((ckpt) => {
      const opt = document.createElement("option");
      opt.value = ckpt.path;
      opt.textContent = `${ckpt.name} (${ckpt.size_mb} MB)`;
      if (activePath && ckpt.path === activePath) {
        opt.selected = true;
      }
      els.ckptSelect.appendChild(opt);
    });
    els.btnLoadSelected.disabled = state.busy || !els.ckptSelect.value;
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`Health check failed (${res.status})`);
      const data = await res.json();
      updateEngineUI(data);
    } catch (err) {
      showError(err.message || "Failed to connect to backend.");
    }
  }

  function dataUrlToFile(dataUrl, filename) {
    const [header, b64] = dataUrl.split(",");
    const mime = (header.match(/data:(.*?);/) || [])[1] || "image/png";
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new File([bytes], filename, { type: mime });
  }

  function setInputFile(file, previewUrl, customMeta) {
    clearError();
    if (state.inputPreviewUrl && state.inputPreviewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.inputPreviewUrl);
    }
    state.inputFile = file;
    state.inputPreviewUrl = previewUrl || URL.createObjectURL(file);
    state.result = null;

    const kb = (file.size / 1024).toFixed(1);
    els.fileMeta.textContent = customMeta || `${file.name} (${kb} KB)`;
    els.btnDesmoke.disabled = state.busy;
    els.btnDlClean.disabled = true;
    els.btnDlSmoke.disabled = true;

    els.emptyState.classList.add("hidden");
    els.singleImg.src = state.inputPreviewUrl;
    setActiveView("single-input");
  }

  function setActiveView(mode) {
    if (mode !== "single-input") {
      state.activeView = mode;
      els.tabs.forEach((tab) => {
        const active = tab.dataset.view === mode;
        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", active ? "true" : "false");
      });
    }

    els.viewSplit.classList.add("hidden");
    els.viewSide.classList.add("hidden");
    els.viewSingle.classList.add("hidden");

    if (!state.result) {
      if (state.inputPreviewUrl) {
        els.emptyState.classList.add("hidden");
        els.singleImg.src = state.inputPreviewUrl;
        els.viewSingle.classList.remove("hidden");
      } else {
        els.emptyState.classList.remove("hidden");
      }
      return;
    }

    els.emptyState.classList.add("hidden");
    const beforeSrc = state.result.input_image || state.inputPreviewUrl;

    if (state.activeView === "split") {
      els.splitBefore.src = beforeSrc;
      els.splitAfter.src = state.result.clean_image;
      els.viewSplit.classList.remove("hidden");
    } else if (state.activeView === "side") {
      els.sideBefore.src = beforeSrc;
      els.sideAfter.src = state.result.clean_image;
      els.viewSide.classList.remove("hidden");
    } else if (state.activeView === "clean") {
      els.singleImg.src = state.result.clean_image;
      els.viewSingle.classList.remove("hidden");
    } else if (state.activeView === "smoke") {
      els.singleImg.src = state.result.smoke_map || state.result.clean_image;
      els.viewSingle.classList.remove("hidden");
    } else if (state.activeView === "heatmap") {
      els.singleImg.src = state.result.smoke_heatmap || state.result.smoke_map || state.result.clean_image;
      els.viewSingle.classList.remove("hidden");
    }
  }

  function updateTelemetry(res) {
    const t = res.timings;
    els.mTotal.textContent = `${t.total_ms.toFixed(1)} ms`;
    els.mInf.textContent = `${t.inference_ms.toFixed(1)} ms`;
    els.mPrepost.textContent = `${t.preprocess_ms.toFixed(1)} / ${t.postprocess_ms.toFixed(1)} ms`;
    els.mFps.textContent = `${t.estimated_fps.toFixed(2)} FPS`;
    els.mSmoke.textContent = `${res.smoke_coverage_pct.toFixed(1)}% / ${res.mean_smoke_density.toFixed(3)}`;
    els.mDims.textContent = `${res.original_size.width}×${res.original_size.height} → ${res.model_size.width}×${res.model_size.height}`;
  }

  async function runDesmoke() {
    if (!state.inputFile || state.busy) return;
    clearError();
    setBusy(true, "De-Smoking...");

    try {
      const form = new FormData();
      form.append("file", state.inputFile);
      form.append("output_format", els.optFormat.value);
      form.append("preserve_aspect", els.optPreserveAspect.checked ? "true" : "false");
      form.append("synthesize_input_smoke", els.optSynthSmoke.checked ? "true" : "false");
      form.append("include_smoke_map", "true");
      form.append("include_heatmap", "true");

      const resChoice = els.optResolution.value;
      if (resChoice !== "native") {
        const [h, w] = resChoice.split("x").map(Number);
        form.append("target_h", String(h));
        form.append("target_w", String(w));
      }

      const response = await fetch("/api/desmoke/image", {
        method: "POST",
        body: form,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || `Inference failed (${response.status})`);
      }

      state.result = payload;
      updateEngineUI(payload.engine);
      updateTelemetry(payload);

      if (state.activeView === "single-input") {
        state.activeView = "split";
      }
      setActiveView(state.activeView || "split");
      els.btnDlClean.disabled = false;
      els.btnDlSmoke.disabled = !payload.smoke_map;
    } catch (err) {
      showError(err.message || "Error running desmoking inference.");
    } finally {
      setBusy(false);
    }
  }

  async function loadSyntheticSample() {
    if (state.busy) return;
    clearError();
    setBusy(true, "Generating sample...");
    try {
      const res = await fetch("/api/sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to generate sample.");
      const file = dataUrlToFile(data.smoky_image, "synthetic_surgical_smoke.png");
      els.optSynthSmoke.checked = false;
      setInputFile(file, data.smoky_image, `Synthetic Surgical Sample (${data.width}×${data.height})`);
      setBusy(false);
      await runDesmoke();
    } catch (err) {
      setBusy(false);
      showError(err.message || "Failed to load sample.");
    }
  }

  async function loadCheckpoint(formData) {
    if (state.busy) return;
    clearError();
    setBusy(true, "Loading checkpoint...");
    try {
      const res = await fetch("/api/checkpoint/load", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load checkpoint.");
      updateEngineUI(data);
    } catch (err) {
      showError(err.message || "Checkpoint load failed.");
    } finally {
      setBusy(false);
    }
  }

  function downloadDataUrl(dataUrl, filename) {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function setSplitPercent(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    const rounded = Math.round(clamped);
    state.splitPct = clamped;
    els.splitFrame.style.setProperty("--split", `${clamped}%`);
    els.splitDivider.setAttribute("aria-valuenow", String(rounded));
    if (els.splitRange) {
      els.splitRange.value = String(rounded);
    }
    if (els.splitReadout) {
      els.splitReadout.textContent = `Split: ${rounded}%`;
    }
  }

  // Event listeners
  els.errorClose.addEventListener("click", clearError);

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) setInputFile(file);
  });

  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) setInputFile(file);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const ext = item.type.split("/")[1] || "png";
          const file = new File([blob], `pasted_image.${ext}`, { type: item.type });
          setInputFile(file);
        }
        break;
      }
    }
  });

  els.btnDesmoke.addEventListener("click", runDesmoke);
  els.btnSample.addEventListener("click", loadSyntheticSample);

  els.tabs.forEach((tab) => {
    tab.addEventListener("click", () => setActiveView(tab.dataset.view));
  });

  els.btnDlClean.addEventListener("click", () => {
    if (!state.result) return;
    const stem = (state.inputFile?.name || "image").replace(/\.[^.]+$/, "");
    downloadDataUrl(state.result.clean_image, `${stem}_clean.${state.result.output_format}`);
  });

  els.btnDlSmoke.addEventListener("click", () => {
    if (!state.result?.smoke_map) return;
    const stem = (state.inputFile?.name || "image").replace(/\.[^.]+$/, "");
    downloadDataUrl(state.result.smoke_map, `${stem}_smoke.png`);
  });

  els.btnRefreshCkpts.addEventListener("click", refreshHealth);
  els.btnLoadSelected.addEventListener("click", () => {
    if (!els.ckptSelect.value) return;
    const form = new FormData();
    form.append("checkpoint_path", els.ckptSelect.value);
    loadCheckpoint(form);
  });

  els.ckptUpload.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    loadCheckpoint(form);
    e.target.value = "";
  });

  els.btnResetDemo.addEventListener("click", () => {
    const form = new FormData();
    form.append("reset_demo", "true");
    loadCheckpoint(form);
  });

  // Split slider drag + keyboard
  let draggingSplit = false;
  function updateSplitFromPointer(clientX) {
    const rect = els.splitFrame.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplitPercent(((clientX - rect.left) / rect.width) * 100);
  }

  els.splitFrame.addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    els.splitFrame.setPointerCapture(e.pointerId);
    updateSplitFromPointer(e.clientX);
  });
  els.splitFrame.addEventListener("pointermove", (e) => {
    if (draggingSplit) updateSplitFromPointer(e.clientX);
  });
  els.splitFrame.addEventListener("pointerup", () => {
    draggingSplit = false;
  });
  els.splitFrame.addEventListener("pointercancel", () => {
    draggingSplit = false;
  });
  els.splitDivider.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 15 : 5;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPercent(state.splitPct - step);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPercent(state.splitPct + step);
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPercent(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPercent(100);
    }
  });
  els.splitRange?.addEventListener("input", (e) => {
    setSplitPercent(Number(e.target.value));
  });
  els.btnSplitReset?.addEventListener("click", () => setSplitPercent(50));

  function setStreamStatus(label, badgeClass, detail) {
    els.streamBadge.textContent = label;
    els.streamBadge.className = `badge ${badgeClass}`;
    if (detail) {
      els.streamState.textContent = detail;
    }
  }

  function stopStream(reason = "Stopped") {
    if (state.streamTimer) {
      clearInterval(state.streamTimer);
      state.streamTimer = null;
    }
    if (state.ws) {
      const sock = state.ws;
      state.ws = null;
      if (sock.readyState === WebSocket.OPEN || sock.readyState === WebSocket.CONNECTING) {
        sock.close(1000, "client stopped");
      }
    }
    els.streamMode.textContent = "--";
    els.btnStreamStart.disabled = false;
    els.btnStreamSend.disabled = true;
    els.btnStreamStop.disabled = true;
    setStreamStatus("Idle", "badge-neutral", reason);
  }

  async function sendCurrentStreamFrame() {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    if (!state.inputFile) {
      setStreamStatus("Connected", "badge-warn", "Load an image or sample first");
      return;
    }
    try {
      const buf = await state.inputFile.arrayBuffer();
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(buf);
      }
    } catch (err) {
      showError(err.message || "Failed to read frame bytes for streaming.");
    }
  }

  function startStream() {
    if (state.ws) return;
    if (!state.inputFile) {
      setStreamStatus("Idle", "badge-warn", "Load an image or sample first");
      showError("Load an image or click 'Load Synthetic Sample' before starting the live stream.");
      return;
    }
    clearError();
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const params = new URLSearchParams();
    params.set("output_format", els.optFormat.value || "jpeg");
    if (els.optPreserveAspect.checked) {
      params.set("preserve_aspect", "true");
    }
    const resChoice = els.optResolution.value;
    if (resChoice !== "native") {
      const [h, w] = resChoice.split("x");
      params.set("target_h", h);
      params.set("target_w", w);
    }

    const wsUrl = `${proto}//${window.location.host}/ws/desmoke?${params.toString()}`;
    setStreamStatus("Connecting", "badge-warn", "Opening /ws/desmoke...");
    els.btnStreamStart.disabled = true;
    els.btnStreamStop.disabled = false;
    els.btnStreamSend.disabled = true;

    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.addEventListener("open", () => {
      els.btnStreamSend.disabled = false;
      setStreamStatus("Streaming", "badge-ok", "Connected");
      sendCurrentStreamFrame();
      state.streamTimer = setInterval(() => {
        if (state.inputFile && state.ws && state.ws.readyState === WebSocket.OPEN) {
          sendCurrentStreamFrame();
        }
      }, 1000);
    });

    ws.addEventListener("message", (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        setStreamStatus("Error", "badge-warn", "Malformed server payload");
        return;
      }

      if (msg.type === "status") {
        els.streamMode.textContent = msg.mode;
        setStreamStatus(
          "Streaming",
          msg.mode === "trained" ? "badge-ok" : "badge-warn",
          msg.warning ? "demo_untrained (active)" : "Connected"
        );
      } else if (msg.type === "frame") {
        els.streamSeq.textContent = `${msg.seq} / ${msg.dropped_frames}`;
        els.streamMode.textContent = msg.mode;
        const t = msg.timings;
        els.mTotal.textContent = `${t.total_ms.toFixed(1)} ms`;
        els.mInf.textContent = `${t.inference_ms.toFixed(1)} ms`;
        els.mPrepost.textContent = `${t.preprocess_ms.toFixed(1)} / ${t.postprocess_ms.toFixed(1)} ms`;
        els.mFps.textContent = `${t.estimated_fps.toFixed(2)} FPS`;
        els.mDims.textContent = `${msg.original_size.width}×${msg.original_size.height} → ${msg.model_size.width}×${msg.model_size.height}`;
        state.result = {
          ...(state.result || {}),
          clean_image: msg.image,
          output_format: msg.output_format,
          original_size: msg.original_size,
          model_size: msg.model_size,
          timings: msg.timings,
        };
        if (state.activeView === "single-input") {
          state.activeView = "split";
        }
        setActiveView(state.activeView || "clean");
        setStreamStatus("Streaming", msg.mode === "trained" ? "badge-ok" : "badge-warn", `Frame #${msg.seq}`);
      } else if (msg.type === "error") {
        setStreamStatus("Error", "badge-warn", msg.code || "Stream error");
        showError(`Stream error (${msg.code || "error"}): ${msg.detail || "Unknown error"}`);
      }
    });

    ws.addEventListener("error", () => {
      setStreamStatus("Error", "badge-warn", "WebSocket connection error");
      showError("WebSocket stream error. Ensure server is running on localhost.");
    });

    ws.addEventListener("close", (evt) => {
      if (state.ws === ws) {
        const msg = evt.code === 1000 ? "Stopped" : `Closed (${evt.code})`;
        stopStream(msg);
      }
    });
  }

  els.btnStreamStart.addEventListener("click", startStream);
  els.btnStreamSend.addEventListener("click", sendCurrentStreamFrame);
  els.btnStreamStop.addEventListener("click", () => stopStream("Stopped"));
  window.addEventListener("beforeunload", () => stopStream("Unloaded"));

  refreshHealth();
})();
