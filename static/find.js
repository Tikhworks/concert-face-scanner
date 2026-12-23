const $ = (id) => document.getElementById(id);

const MAX_PHOTOS = 3;

const appState = {
  info: null,
  // Each slot: { id, filename, active_token, faces: [{ token, index, crop_b64 }] }
  slots: [],
  selectedSlotId: null,
  activeMoment: null,
};

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return [hh, mm, ss].map((v) => String(v).padStart(2, "0")).join(":");
}

function fmtNum(n) {
  return Number(n || 0).toLocaleString("ru-RU");
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 2800);
}

function showError(msg) {
  const box = $("errorBox");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

async function loadInfo() {
  try {
    const res = await fetch("/api/public/info");
    if (!res.ok) throw new Error();
    const info = await res.json();
    appState.info = info;
    $("concertStats").textContent = `${fmtNum(info.total_faces)} лиц в базе • ${fmtTime(info.duration)}`;
    $("concertSubtitle").textContent = `${info.title} — загрузите от 1 до 3 фото, и нейросеть за секунду покажет все моменты, где вы попали в кадр.`;
  } catch {
    $("concertStats").textContent = "База концерта готова";
  }
}

async function handleFilesUpload(fileList) {
  const incoming = Array.from(fileList || []).filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|heic)$/i.test(f.name));
  if (!incoming.length) return;

  const remaining = MAX_PHOTOS - appState.slots.length;
  if (remaining <= 0) {
    toast(`Можно загрузить максимум ${MAX_PHOTOS} фото. Удалите одно, чтобы добавить новое.`);
    return;
  }

  const toUpload = incoming.slice(0, remaining);
  if (incoming.length > remaining) {
    toast(`Взяли первые ${remaining} фото (максимум ${MAX_PHOTOS}).`);
  }

  showError(null);
  $("dropIdle").classList.add("hidden");
  $("dropLoading").classList.remove("hidden");

  try {
    const fd = new FormData();
    toUpload.forEach((f) => fd.append("files", f));

    const res = await fetch("/api/public/extract-faces", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Не удалось обработать фото");
    }

    if (data.warnings && data.warnings.length) {
      showError(data.warnings.join(" • "));
    }

    appState.slots.push(...data.slots);
    const multiSlot = data.slots.find((s) => s.faces.length > 1);
    appState.selectedSlotId = multiSlot ? multiSlot.id : appState.slots[appState.slots.length - 1]?.id || null;

    renderSlots();
    renderMultiFacePicker();
    await runSearch();
  } catch (err) {
    showError(err.message);
  } finally {
    $("dropLoading").classList.add("hidden");
    $("dropIdle").classList.remove("hidden");
    $("photoInput").value = "";
  }
}

async function runSearch() {
  const tokens = appState.slots.map((s) => s.active_token).filter(Boolean);
  if (!tokens.length) {
    $("resultsSection").classList.add("hidden");
    return;
  }
  try {
    const res = await fetch("/api/public/search-token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tokens,
        threshold: parseFloat($("threshSlider").value),
        group_episodes: $("groupToggle").checked,
        sort_by: $("sortSelect").value,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Ошибка поиска");
    renderResults(data);
  } catch (err) {
    showError(err.message);
  }
}

function renderSlots() {
  const wrap = $("slotsWrap");
  const row = $("slotsRow");
  const count = appState.slots.length;

  $("dropzone").classList.toggle("hidden", count >= MAX_PHOTOS);
  wrap.classList.toggle("hidden", count === 0);
  if (count === 0) return;

  $("slotsCount").textContent = `Загружено фото: ${count} / ${MAX_PHOTOS}`;
  row.innerHTML = "";

  appState.slots.forEach((slot, idx) => {
    const activeFace = slot.faces.find((f) => f.token === slot.active_token) || slot.faces[0];
    const tile = document.createElement("div");
    tile.className = "slot-tile" + (slot.id === appState.selectedSlotId && slot.faces.length > 1 ? " selected" : "");
    tile.innerHTML = `
      <img src="${activeFace.crop_b64}" alt="Фото ${idx + 1}" />
      <button type="button" class="slot-del" title="Удалить фото">✕</button>
      ${slot.faces.length > 1 ? `<span class="slot-multi-badge">${slot.faces.length} лиц ▾</span>` : ""}
    `;
    tile.onclick = () => {
      appState.selectedSlotId = slot.id;
      renderSlots();
      renderMultiFacePicker();
    };
    tile.querySelector(".slot-del").onclick = (e) => {
      e.stopPropagation();
      appState.slots = appState.slots.filter((s) => s.id !== slot.id);
      if (appState.selectedSlotId === slot.id) {
        appState.selectedSlotId = appState.slots[0]?.id || null;
      }
      renderSlots();
      renderMultiFacePicker();
      runSearch();
    };
    row.appendChild(tile);
  });

  if (count < MAX_PHOTOS) {
    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "slot-add";
    addBtn.innerHTML = `<strong>+</strong><span>Ещё фото</span>`;
    addBtn.onclick = () => $("photoInput").click();
    row.appendChild(addBtn);
  }
}

function renderMultiFacePicker() {
  const wrap = $("multiFaceWrap");
  const list = $("multiFaceList");
  const slot = appState.slots.find((s) => s.id === appState.selectedSlotId);

  if (!slot || slot.faces.length <= 1) {
    wrap.classList.add("hidden");
    list.innerHTML = "";
    return;
  }

  wrap.classList.remove("hidden");
  $("multiFaceTitle").textContent = `На фото «${slot.filename}» найдено несколько человек — выберите, кого искать:`;
  list.innerHTML = "";
  slot.faces.forEach((f) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "face-pick-btn" + (f.token === slot.active_token ? " active" : "");
    btn.innerHTML = `<img src="${f.crop_b64}" alt="Лицо ${f.index}" />`;
    btn.onclick = () => {
      slot.active_token = f.token;
      renderSlots();
      renderMultiFacePicker();
      runSearch();
    };
    list.appendChild(btn);
  });
}

function renderResults(data) {
  $("resultsSection").classList.remove("hidden");
  const grid = $("resultsGrid");
  const summary = $("resultsSummary");
  grid.innerHTML = "";

  const photosText =
    data.photos_used > 1 ? ` (по ${data.photos_used} фото)` : "";

  if (!data.results || !data.results.length) {
    summary.textContent = `Совпадений с текущим порогом не найдено${photosText}.`;
    grid.innerHTML = `<div class="empty-msg">Ничего не нашлось. Попробуйте нажать <strong>«Шире»</strong> выше или добавить ещё 1–2 фото с другого ракурса.</div>`;
    return;
  }

  summary.textContent = data.grouped
    ? `Найдено моментов: ${data.results.length} (всего кадров: ${data.total_raw})${photosText}`
    : `Найдено кадров: ${data.results.length}${photosText}`;

  data.results.forEach((item) => {
    const isEp = !!item.is_episode;
    const face = isEp ? item.best_face : item;
    const sim = isEp ? item.best_similarity : item.similarity;
    const simPct = Math.round(sim * 100);
    const simCls = sim >= 0.48 ? "sim-high" : sim >= 0.38 ? "sim-mid" : "sim-low";
    const timeLabel =
      isEp && item.count > 1
        ? `${fmtTime(item.start_sec)} – ${fmtTime(item.end_sec)}`
        : fmtTime(face.timestamp_sec);

    const card = document.createElement("div");
    card.className = "moment-card";
    card.innerHTML = `
      <div class="moment-img-wrap">
        <img src="${face.crop_url}" loading="lazy" alt="Момент" />
        <span class="sim-badge ${simCls}">${simPct}%</span>
      </div>
      <div class="moment-foot">
        <span class="moment-time">${timeLabel}</span>
        ${isEp && item.count > 1 ? `<span class="moment-count">${item.count} кадр.</span>` : ""}
      </div>
    `;
    card.onclick = () => openMoment(face, sim);
    grid.appendChild(card);
  });
}

// ---------- Modal ----------

function getYoutubeUrl(sec) {
  const base = appState.info?.youtube_url;
  if (!base) return "";
  const sep = base.includes("?") ? "&" : "?";
  return `${base}${sep}t=${Math.max(0, Math.floor(sec) - 1)}s`;
}

function openMoment(face, sim) {
  appState.activeMoment = face;
  const t = face.timestamp_sec;
  $("modalTime").textContent = `Таймкод ${fmtTime(t)}`;
  $("modalMeta").textContent = `Сходство: ${Math.round(sim * 100)}%`;

  const bboxParam = face.bbox ? `&bbox=${face.bbox.join(",")}` : "";
  const frameUrl = `/api/public/frame?t=${t}${bboxParam}`;
  $("modalFrameImg").src = frameUrl;
  $("btnDownloadFrame").href = `${frameUrl}&download=1`;

  const ytUrl = getYoutubeUrl(t);
  if (ytUrl) {
    $("btnYt").href = ytUrl;
    $("btnYt").classList.remove("hidden");
  } else {
    $("btnYt").classList.add("hidden");
  }

  switchModalMode("frame");
  $("momentModal").classList.remove("hidden");
}

function switchModalMode(mode) {
  const isVid = mode === "video";
  $("modalFrameWrap").classList.toggle("hidden", isVid);
  $("modalVideoWrap").classList.toggle("hidden", !isVid);
  $("btnShowFrame").className = isVid ? "btn btn-ghost btn-sm" : "btn btn-primary btn-sm";
  $("btnShowVideo").className = isVid ? "btn btn-primary btn-sm" : "btn btn-ghost btn-sm";

  const v = $("modalVideo");
  if (isVid && appState.activeMoment) {
    if (!v.src.endsWith("/api/public/video")) {
      v.src = "/api/public/video";
    }
    const seekTo = Math.max(0, appState.activeMoment.timestamp_sec - 2);
    const playNow = () => {
      v.currentTime = seekTo;
      v.play().catch(() => {});
    };
    if (v.readyState >= 1) playNow();
    else v.onloadedmetadata = playNow;
  } else {
    v.pause();
  }
}

function closeModal() {
  $("modalVideo").pause();
  $("momentModal").classList.add("hidden");
}

$("btnShowFrame").onclick = () => switchModalMode("frame");
$("btnShowVideo").onclick = () => switchModalMode("video");
$("modalClose").onclick = closeModal;
$("modalBackdrop").onclick = closeModal;

$("btnCopyLink").onclick = async () => {
  if (!appState.activeMoment) return;
  const yt = getYoutubeUrl(appState.activeMoment.timestamp_sec);
  const text = yt || `Таймкод концерта: ${fmtTime(appState.activeMoment.timestamp_sec)}`;
  try {
    await navigator.clipboard.writeText(text);
    toast("Ссылка на момент скопирована!");
  } catch {
    toast(text);
  }
};

// ---------- Controls & Drag-and-Drop ----------

$("photoInput").onchange = (e) => handleFilesUpload(e.target.files);

$("btnClearSlots").onclick = () => {
  appState.slots = [];
  appState.selectedSlotId = null;
  showError(null);
  renderSlots();
  renderMultiFacePicker();
  $("resultsSection").classList.add("hidden");
};

const dz = $("dropzone");
["dragenter", "dragover"].forEach((ev) => {
  dz.addEventListener(ev, (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((ev) => {
  dz.addEventListener(ev, (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
  });
});
dz.addEventListener("drop", (e) => handleFilesUpload(e.dataTransfer?.files));

function setThreshold(val) {
  $("threshSlider").value = val;
  $("threshVal").textContent = `${Math.round(val * 100)}%`;
  document.querySelectorAll(".chip").forEach((c) => {
    c.classList.toggle("active", Math.abs(parseFloat(c.dataset.thresh) - val) < 0.005);
  });
}

document.querySelectorAll(".chip").forEach((c) => {
  c.onclick = () => {
    setThreshold(parseFloat(c.dataset.thresh));
    runSearch();
  };
});

$("threshSlider").oninput = () => setThreshold(parseFloat($("threshSlider").value));
$("threshSlider").onchange = runSearch;
$("groupToggle").onchange = runSearch;
$("sortSelect").onchange = runSearch;

loadInfo();
