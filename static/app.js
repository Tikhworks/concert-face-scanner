const state = {
  videos: [],
  activeVideo: null,
  persons: [],
  presets: {},
  scan: null,
  galleryOffset: 0,
  galleryLimit: 60,
  galleryTotal: 0,
  inspectFace: null,
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

function fmtTime(sec) {
  if (sec == null || isNaN(sec)) return "00:00:00";
  const s = Math.max(0, Math.floor(sec));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return [hh, mm, ss].map((v) => String(v).padStart(2, "0")).join(":");
}

function parseTime(str) {
  if (!str || !str.trim()) return null;
  const s = str.trim();
  if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);
  const parts = s.split(":").map(Number);
  if (parts.some(isNaN)) return null;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

// ---------- Tabs ----------

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "gallery" && state.activeVideo) {
      loadGallery();
    }
  });
});

// ---------- Bootstrap ----------

async function loadBootstrap() {
  const data = await api("/api/bootstrap");
  state.videos = data.videos;
  state.persons = data.persons;
  state.presets = data.presets;
  state.scan = data.scan;
  state.activeVideo = state.videos[0] || null;

  renderPresets();
  renderVideoHeader();
  renderPersons();
  renderScanState(state.scan);

  if (state.scan && state.scan.running) {
    startPolling();
  }
}

function renderPresets() {
  const sel = $("scanPreset");
  sel.innerHTML = "";
  Object.entries(state.presets).forEach(([k, v]) => {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = v.label;
    if (k === "balanced") opt.selected = true;
    sel.appendChild(opt);
  });
}

function renderVideoHeader() {
  const v = state.activeVideo;
  if (!v) {
    $("videoMeta").textContent = "Видео не выбрано — нажмите «Выбрать видео»";
    $("statTotalFaces").textContent = "0";
    $("statScanned").textContent = "00:00:00";
    return;
  }
  $("videoMeta").textContent = `${v.title} • ${v.width}×${v.height} • ${fmtTime(v.duration)}`;
  $("statTotalFaces").textContent = String(v.total_faces || 0);
  $("statScanned").textContent = `${fmtTime(v.last_scanned_sec || 0)} / ${fmtTime(v.duration)}`;
  $("videoPathInput").value = v.path;
  $("videoYtInput").value = v.youtube_url || "";
  $("scanEnd").placeholder = fmtTime(v.duration);
}

// ---------- Persons ----------

function renderPersons() {
  const list = $("personsList");
  const pickerSel = $("pickerTargetPerson");
  const searchSel = $("searchPerson");
  const inspectSel = $("inspectAddPersonSelect");

  const prevSearch = searchSel.value;
  const prevPicker = pickerSel.value;

  pickerSel.innerHTML = "";
  searchSel.innerHTML = "";
  inspectSel.innerHTML = "";

  if (!state.persons.length) {
    list.innerHTML = `<div class="empty-state">Добавьте себя и родственников (например: «Я», «Мама», «Брат»), затем загрузите фото или выберите лицо прямо из кадра видео.</div>`;
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Сначала добавьте профиль";
    pickerSel.appendChild(opt.cloneNode(true));
    searchSel.appendChild(opt.cloneNode(true));
    inspectSel.appendChild(opt.cloneNode(true));
    return;
  }

  state.persons.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.id;
    o.textContent = `${p.name} (${p.refs.length} фото)`;
    pickerSel.appendChild(o.cloneNode(true));
    searchSel.appendChild(o.cloneNode(true));
    inspectSel.appendChild(o.cloneNode(true));
  });

  if (prevSearch) searchSel.value = prevSearch;
  if (prevPicker) pickerSel.value = prevPicker;

  list.innerHTML = "";
  state.persons.forEach((p) => {
    const card = document.createElement("div");
    card.className = "person-card";
    card.innerHTML = `
      <div class="person-top">
        <div class="person-name-wrap">
          <span class="color-dot" style="background:${p.color}"></span>
          <span>${p.name}</span>
          <span class="video-meta">(${p.refs.length} образц.)</span>
        </div>
        <div style="display:flex;gap:6px;">
          <button class="btn btn-ghost btn-sm btn-quick-search">Найти в видео</button>
          <button class="btn btn-danger-ghost btn-sm btn-del-person">Удалить</button>
        </div>
      </div>
      <div class="refs-row"></div>
    `;

    card.querySelector(".btn-quick-search").onclick = () => {
      searchSel.value = String(p.id);
      document.querySelector('[data-tab="search"]').click();
      runSearch({ person_id: p.id });
    };

    card.querySelector(".btn-del-person").onclick = async () => {
      if (!confirm(`Удалить профиль «${p.name}»?`)) return;
      await api(`/api/persons/${p.id}`, { method: "DELETE" });
      state.persons = await api("/api/persons");
      renderPersons();
      toast(`Профиль «${p.name}» удалён`);
    };

    const row = card.querySelector(".refs-row");
    p.refs.forEach((r) => {
      const thumb = document.createElement("div");
      thumb.className = "ref-thumb";
      thumb.title = r.source_info || "";
      thumb.innerHTML = `<img src="${r.image_url}" alt="ref" /><button class="ref-del" title="Удалить">✕</button>`;
      thumb.querySelector(".ref-del").onclick = async () => {
        await api(`/api/persons/refs/${r.id}`, { method: "DELETE" });
        state.persons = await api("/api/persons");
        renderPersons();
      };
      row.appendChild(thumb);
    });

    const uploadLabel = document.createElement("label");
    uploadLabel.className = "upload-tile";
    uploadLabel.innerHTML = `<strong>+</strong><span>Фото</span><input type="file" accept="image/*" multiple style="display:none" />`;
    uploadLabel.querySelector("input").onchange = async (e) => {
      const files = Array.from(e.target.files || []);
      for (const f of files) {
        const fd = new FormData();
        fd.append("file", f);
        try {
          await api(`/api/persons/${p.id}/ref-upload`, { method: "POST", body: fd });
          toast(`Добавлено фото для «${p.name}»`);
        } catch (err) {
          toast(`Ошибка (${f.name}): ${err.message}`);
        }
      }
      state.persons = await api("/api/persons");
      renderPersons();
    };
    row.appendChild(uploadLabel);
    list.appendChild(card);
  });
}

$("addPersonForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = $("newPersonName").value.trim();
  if (!name) return;
  await api("/api/persons", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  $("newPersonName").value = "";
  state.persons = await api("/api/persons");
  renderPersons();
  toast(`Профиль «${name}» создан`);
});

// ---------- Interactive Frame Picker ----------

async function grabPickerFrame() {
  if (!state.activeVideo) return toast("Сначала выберите видео");
  const sec = parseTime($("pickerTime").value);
  if (sec == null) return toast("Введите корректное время (например 06:40 или 400)");
  $("btnGrabFrame").disabled = true;
  $("btnGrabFrame").textContent = "Извлекаю...";
  try {
    const res = await api("/api/video/frame-faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: state.activeVideo.id,
        timestamp_sec: sec,
        tiled: $("pickerTiled").checked,
      }),
    });
    renderPickerFrame(res);
  } catch (err) {
    toast(err.message);
  } finally {
    $("btnGrabFrame").disabled = false;
    $("btnGrabFrame").textContent = "Открыть кадр";
  }
}

function renderPickerFrame(data) {
  $("pickerFrameWrap").classList.remove("hidden");
  $("pickerImg").src = data.frame_b64;
  const overlay = $("pickerOverlay");
  const strip = $("pickerFacesStrip");
  overlay.innerHTML = "";
  strip.innerHTML = "";

  if (!data.faces.length) {
    strip.innerHTML = `<div class="hint">На этом кадре лица не найдены. Попробуйте шагнуть ±1с.</div>`;
    return;
  }

  const addFaceToSelected = async (face) => {
    const pid = Number($("pickerTargetPerson").value);
    if (!pid) return toast("Сначала создайте профиль слева (например «Я»)");
    try {
      await api(`/api/persons/${pid}/ref-from-temp`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ temp_face_id: face.temp_face_id }),
      });
      state.persons = await api("/api/persons");
      renderPersons();
      toast(`Лицо #${face.index} добавлено в профиль!`);
    } catch (err) {
      toast(err.message);
    }
  };

  data.faces.forEach((f) => {
    const [x1, y1, x2, y2] = f.norm_bbox;
    const box = document.createElement("button");
    box.className = "bbox-btn";
    box.style.left = `${x1 * 100}%`;
    box.style.top = `${y1 * 100}%`;
    box.style.width = `${(x2 - x1) * 100}%`;
    box.style.height = `${(y2 - y1) * 100}%`;
    box.title = `Нажмите, чтобы добавить лицо #${f.index} в выбранный профиль`;
    box.innerHTML = `<span class="bbox-tag">#${f.index}</span>`;
    box.onclick = () => addFaceToSelected(f);
    overlay.appendChild(box);

    const card = document.createElement("div");
    card.className = "picker-face-card";
    card.innerHTML = `
      <img src="${f.crop_b64}" alt="face" />
      <small>#${f.index} • ${(f.score * 100).toFixed(0)}%</small>
    `;
    card.onclick = () => addFaceToSelected(f);
    strip.appendChild(card);
  });
}

$("btnGrabFrame").onclick = grabPickerFrame;
document.querySelectorAll("[data-step]").forEach((btn) => {
  btn.onclick = () => {
    const cur = parseTime($("pickerTime").value) || 0;
    const next = Math.max(0, cur + Number(btn.dataset.step));
    $("pickerTime").value = fmtTime(next);
    grabPickerFrame();
  };
});

// ---------- Scanner ----------

$("btnResumeTime").onclick = () => {
  if (!state.activeVideo) return;
  $("scanStart").value = fmtTime(state.activeVideo.last_scanned_sec || 0);
  toast(`Старт установлен на ${$("scanStart").value}`);
};

$("btnClearFaces").onclick = async () => {
  if (!state.activeVideo) return;
  if (!confirm("Удалить все проиндексированные лица для этого видео?")) return;
  const res = await api(`/api/videos/${state.activeVideo.id}/faces`, { method: "DELETE" });
  state.activeVideo = res.video;
  renderVideoHeader();
  toast("База лиц очищена");
};

$("btnStartScan").onclick = async () => {
  if (!state.activeVideo) return toast("Сначала выберите видео");
  const startSec = parseTime($("scanStart").value) || 0;
  const endSec = parseTime($("scanEnd").value);
  try {
    const res = await api("/api/scan/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: state.activeVideo.id,
        start_sec: startSec,
        end_sec: endSec,
        interval_sec: parseFloat($("scanInterval").value),
        preset: $("scanPreset").value,
        det_thresh: parseFloat($("scanDetThresh").value),
        live_match_thresh: parseFloat($("scanLiveThresh").value),
      }),
    });
    renderScanState(res.scan);
    startPolling();
    toast("Сканирование запущено!");
  } catch (err) {
    toast(err.message);
  }
};

$("btnStopScan").onclick = async () => {
  const res = await api("/api/scan/stop", { method: "POST" });
  renderScanState(res.scan);
  toast("Останавливаю сканирование...");
};

function startPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const data = await api("/api/scan/status");
      if (data.video) {
        state.activeVideo = data.video;
        renderVideoHeader();
      }
      renderScanState(data.scan);
      if (!data.scan.running) {
        clearInterval(state.pollTimer);
      }
    } catch (_) {}
  }, 1500);
}

function renderScanState(st) {
  if (!st) return;
  const running = !!st.running;
  $("btnStartScan").classList.toggle("hidden", running);
  $("btnStopScan").classList.toggle("hidden", !running);
  $("scanBadge").classList.toggle("hidden", !running);

  const span = Math.max(0.1, (st.end_sec || 0) - (st.start_sec || 0));
  const done = Math.max(0, (st.current_sec || 0) - (st.start_sec || 0));
  const pct = st.end_sec ? Math.min(100, (done / span) * 100) : 0;

  $("scanBarFill").style.width = `${pct.toFixed(1)}%`;
  $("scanPercent").textContent = `${pct.toFixed(1)}%`;
  $("scanPos").textContent = fmtTime(st.current_sec || 0);
  $("scanFrames").textContent = String(st.frames_processed || 0);
  $("scanFaces").textContent = String(st.faces_found || 0);
  $("scanFps").textContent = String(st.fps_processing || 0);
  $("scanEta").textContent = st.eta_sec != null ? fmtTime(st.eta_sec) : "—";
  $("scanStatusText").textContent = running
    ? "Идёт сканирование..."
    : pct >= 99.5
    ? "Сканирование завершено"
    : "Готов к сканированию";

  const errEl = $("scanError");
  if (st.error) {
    errEl.textContent = `Ошибка: ${st.error}`;
    errEl.classList.remove("hidden");
  } else {
    errEl.classList.add("hidden");
  }

  const grid = $("liveMatchesGrid");
  if (st.live_matches && st.live_matches.length) {
    grid.innerHTML = "";
    st.live_matches.forEach((m) => {
      const card = document.createElement("div");
      card.className = "match-card";
      card.innerHTML = `
        <div class="match-img-wrap">
          <img src="${m.crop_url}" loading="lazy" alt="match" />
          <span class="person-pill" style="background:${m.person_color}">${m.person_name}</span>
          <span class="sim-pill">${(m.similarity * 100).toFixed(0)}%</span>
        </div>
        <div class="match-info">
          <span class="match-time">${fmtTime(m.timestamp_sec)}</span>
        </div>
      `;
      card.onclick = () =>
        openInspect({
          id: null,
          timestamp_sec: m.timestamp_sec,
          bbox: m.bbox,
          crop_url: m.crop_url,
          similarity: m.similarity,
        });
      grid.appendChild(card);
    });
  }
}

// ---------- Search ----------

$("searchThresh").oninput = () => {
  $("searchThreshVal").textContent = Number($("searchThresh").value).toFixed(2);
};

$("searchThresh").onchange = () => {
  const pid = Number($("searchPerson").value);
  if (pid) runSearch({ person_id: pid });
};

$("btnRunSearch").onclick = () => {
  const pid = Number($("searchPerson").value);
  if (!pid) return toast("Выберите профиль для поиска");
  runSearch({ person_id: pid });
};

async function runSearch(query) {
  if (!state.activeVideo) return toast("Сначала выберите видео");
  const payload = {
    video_id: state.activeVideo.id,
    threshold: parseFloat($("searchThresh").value),
    group_episodes: $("searchGrouped").checked,
    sort_by: $("searchSort").value,
    ...query,
  };
  try {
    const res = await api("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderSearchResults(res);
  } catch (err) {
    toast(err.message);
  }
}

function renderSearchResults(res) {
  const grid = $("searchResults");
  const summary = $("searchSummary");
  if (!res.results.length) {
    summary.textContent = `По запросу «${res.label}» совпадений не найдено.`;
    grid.innerHTML = `<div class="empty-state">Совпадений не найдено. Попробуйте чуть снизить порог сходства (например, до 0.32–0.35) или добавить ещё одно фото.</div>`;
    return;
  }

  summary.textContent = res.grouped
    ? `«${res.label}»: найдено ${res.results.length} эпизодов (${res.total_raw} кадров)`
    : `«${res.label}»: найдено ${res.results.length} кадров`;

  grid.innerHTML = "";
  res.results.forEach((item) => {
    const isEp = !!item.is_episode;
    const face = isEp ? item.best_face : item;
    const sim = isEp ? item.best_similarity : item.similarity;
    const timeLabel =
      isEp && item.count > 1
        ? `${fmtTime(item.start_sec)}–${fmtTime(item.end_sec)}`
        : fmtTime(face.timestamp_sec);

    const card = document.createElement("div");
    card.className = "match-card";
    card.innerHTML = `
      <div class="match-img-wrap">
        <img src="${face.crop_url}" loading="lazy" alt="face" />
        <span class="sim-pill">${(sim * 100).toFixed(0)}%</span>
      </div>
      <div class="match-info">
        <span class="match-time">${timeLabel}</span>
        ${isEp ? `<span class="match-sub">${item.count} кадр.</span>` : ""}
      </div>
    `;
    card.onclick = () => openInspect(face);
    grid.appendChild(card);
  });
}

// ---------- Gallery ----------

async function loadGallery() {
  if (!state.activeVideo) return;
  const params = new URLSearchParams({
    video_id: state.activeVideo.id,
    offset: state.galleryOffset,
    limit: state.galleryLimit,
  });
  const s = parseTime($("galStart").value);
  const e = parseTime($("galEnd").value);
  if (s != null) params.set("start_sec", s);
  if (e != null) params.set("end_sec", e);

  const res = await api(`/api/faces?${params.toString()}`);
  state.galleryTotal = res.total;
  const from = res.total ? res.offset + 1 : 0;
  const to = Math.min(res.total, res.offset + res.items.length);
  $("galPageInfo").textContent = `${from}–${to} из ${res.total}`;

  const grid = $("galleryGrid");
  grid.innerHTML = "";
  if (!res.items.length) {
    grid.innerHTML = `<div class="empty-state">В базе пока нет лиц за этот интервал. Запустите сканирование во вкладке «Сканирование».</div>`;
    return;
  }
  res.items.forEach((face) => {
    const card = document.createElement("div");
    card.className = "match-card";
    card.innerHTML = `
      <div class="match-img-wrap">
        <img src="${face.crop_url}" loading="lazy" alt="face" />
      </div>
      <div class="match-info">
        <span class="match-time">${fmtTime(face.timestamp_sec)}</span>
        <span class="match-sub">${(face.det_score * 100).toFixed(0)}%</span>
      </div>
    `;
    card.onclick = () => openInspect(face);
    grid.appendChild(card);
  });
}

$("btnLoadGallery").onclick = () => {
  state.galleryOffset = 0;
  loadGallery();
};
$("btnGalPrev").onclick = () => {
  state.galleryOffset = Math.max(0, state.galleryOffset - state.galleryLimit);
  loadGallery();
};
$("btnGalNext").onclick = () => {
  if (state.galleryOffset + state.galleryLimit < state.galleryTotal) {
    state.galleryOffset += state.galleryLimit;
    loadGallery();
  }
};

// ---------- Inspect Modal ----------

function openInspect(face) {
  state.inspectFace = face;
  const v = state.activeVideo;
  const t = face.timestamp_sec;
  $("inspectTitle").textContent = `Момент ${fmtTime(t)}`;
  $("inspectSub").textContent =
    face.similarity != null
      ? `Сходство: ${(face.similarity * 100).toFixed(1)}%`
      : `Уверенность детекции: ${((face.det_score || 0) * 100).toFixed(0)}%`;

  const bboxParam = face.bbox ? `&bbox=${face.bbox.join(",")}` : "";
  $("inspectFrameImg").src = `/api/video/frame?video_id=${v.id}&t=${t}${bboxParam}`;
  $("inspectCropImg").src = face.crop_url;

  const ytBtn = $("btnYoutubeLink");
  if (v.youtube_url) {
    const sep = v.youtube_url.includes("?") ? "&" : "?";
    ytBtn.href = `${v.youtube_url}${sep}t=${Math.max(0, Math.floor(t) - 1)}s`;
    ytBtn.classList.remove("hidden");
  } else {
    ytBtn.classList.add("hidden");
  }

  $("btnFindSimilarFace").classList.toggle("hidden", !face.id);
  $("btnAddMatchAsRef").disabled = !face.id;

  showInspectMode("frame");
  $("inspectModal").classList.remove("hidden");
}

function showInspectMode(mode) {
  const isVideo = mode === "video";
  $("inspectFrameBox").classList.toggle("hidden", isVideo);
  $("inspectVideoBox").classList.toggle("hidden", !isVideo);
  $("btnModeFrame").className = isVideo ? "btn btn-sm btn-ghost" : "btn btn-sm btn-primary";
  $("btnModeVideo").className = isVideo ? "btn btn-sm btn-primary" : "btn btn-sm btn-ghost";

  const vidEl = $("inspectVideo");
  if (isVideo && state.activeVideo && state.inspectFace) {
    const src = `/api/video/stream/${state.activeVideo.id}`;
    if (!vidEl.src.endsWith(src)) {
      vidEl.src = src;
    }
    const seekTo = Math.max(0, state.inspectFace.timestamp_sec - 2);
    const playAt = () => {
      vidEl.currentTime = seekTo;
      vidEl.play().catch(() => {});
    };
    if (vidEl.readyState >= 1) playAt();
    else vidEl.onloadedmetadata = playAt;
  } else {
    vidEl.pause();
  }
}

$("btnModeFrame").onclick = () => showInspectMode("frame");
$("btnModeVideo").onclick = () => showInspectMode("video");

function closeInspect() {
  $("inspectVideo").pause();
  $("inspectModal").classList.add("hidden");
}

$("btnCloseInspect").onclick = closeInspect;
$("inspectModal").querySelector(".modal-backdrop").onclick = closeInspect;

$("btnFindSimilarFace").onclick = () => {
  if (!state.inspectFace || !state.inspectFace.id) return;
  const fid = state.inspectFace.id;
  closeInspect();
  document.querySelector('[data-tab="search"]').click();
  runSearch({ face_id: fid });
};

$("btnAddMatchAsRef").onclick = async () => {
  const pid = Number($("inspectAddPersonSelect").value);
  if (!pid || !state.inspectFace?.id) return toast("Выберите профиль");
  await api(`/api/persons/${pid}/ref-from-face`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ face_id: state.inspectFace.id }),
  });
  state.persons = await api("/api/persons");
  renderPersons();
  toast("Лицо добавлено в образцы профиля!");
};

// ---------- Video Select & YouTube Download Modal ----------

let ytPollTimer = null;

function switchVideoModalTab(tab) {
  const isYt = tab === "youtube";
  $("videoSelectForm").classList.toggle("hidden", isYt);
  $("youtubeDownloadForm").classList.toggle("hidden", !isYt);
  $("btnTabLocalVideo").className = isYt ? "btn btn-sm btn-ghost" : "btn btn-sm btn-primary";
  $("btnTabYoutube").className = isYt ? "btn btn-sm btn-primary" : "btn btn-sm btn-ghost";
}

$("btnTabLocalVideo").onclick = () => switchVideoModalTab("local");
$("btnTabYoutube").onclick = () => switchVideoModalTab("youtube");

async function openVideoModal() {
  $("videoModal").classList.remove("hidden");
  try {
    const [filesData, ytData] = await Promise.all([
      api("/api/videos/local-files"),
      api("/api/youtube/status").catch(() => null),
    ]);
    $("btnBrowseVideo").classList.toggle("hidden", !filesData.can_browse);
    const wrap = $("localVideosWrap");
    const list = $("localVideosList");
    if (filesData.files && filesData.files.length) {
      wrap.classList.remove("hidden");
      list.innerHTML = "";
      filesData.files.forEach((f) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-ghost btn-sm";
        btn.style.justifyContent = "space-between";
        btn.style.width = "100%";
        const sizeLabel = f.size_mb >= 1024 ? `${(f.size_mb / 1024).toFixed(1)} ГБ` : `${f.size_mb} МБ`;
        btn.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${f.name}</span><span class="video-meta">${f.folder} • ${sizeLabel}</span>`;
        btn.onclick = () => {
          $("videoPathInput").value = f.path;
        };
        list.appendChild(btn);
      });
    } else {
      wrap.classList.add("hidden");
    }

    if (ytData && ytData.download && ytData.download.running) {
      switchVideoModalTab("youtube");
      renderYtDownload(ytData.download);
      startYtPolling();
    }
  } catch (_) {}
}

function renderYtDownload(st) {
  if (!st) return;
  const running = !!st.running;
  $("ytProgressBox").classList.remove("hidden");
  $("btnYtStart").disabled = running;
  $("btnYtCancel").classList.toggle("hidden", !running);
  $("ytStatusText").textContent = st.status_text || "";
  $("ytPercent").textContent = `${Number(st.percent || 0).toFixed(1)}%`;
  $("ytBarFill").style.width = `${Math.min(100, Number(st.percent || 0)).toFixed(1)}%`;
  $("ytTotal").textContent = st.total || "—";
  $("ytSpeed").textContent = st.speed || "—";
  $("ytEta").textContent = st.eta || "—";

  const errEl = $("ytError");
  if (st.error) {
    errEl.textContent = st.error;
    errEl.classList.remove("hidden");
  } else {
    errEl.classList.add("hidden");
  }

  if (!running && st.video) {
    state.activeVideo = st.video;
    renderVideoHeader();
    toast("Видео скачано и подключено!");
    setTimeout(() => $("videoModal").classList.add("hidden"), 900);
  }
}

function startYtPolling() {
  clearInterval(ytPollTimer);
  ytPollTimer = setInterval(async () => {
    try {
      const res = await api("/api/youtube/status");
      renderYtDownload(res.download);
      if (!res.download.running) {
        clearInterval(ytPollTimer);
      }
    } catch (_) {}
  }, 1200);
}

$("youtubeDownloadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await api("/api/youtube/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: $("ytUrlInput").value,
        quality: $("ytQualitySelect").value,
      }),
    });
    renderYtDownload(res.download);
    startYtPolling();
    toast("Загрузка с YouTube запущена!");
  } catch (err) {
    toast(err.message);
  }
});

$("btnYtCancel").onclick = async () => {
  await api("/api/youtube/cancel", { method: "POST" });
  toast("Отменяю загрузку...");
};

$("btnVideoModal").onclick = openVideoModal;
$("btnCloseVideoModal").onclick = () => $("videoModal").classList.add("hidden");
$("videoModal").querySelector(".modal-backdrop").onclick = () =>
  $("videoModal").classList.add("hidden");

$("btnBrowseVideo").onclick = async () => {
  try {
    const res = await api("/api/videos/browse", { method: "POST" });
    if (res.path) {
      $("videoPathInput").value = res.path;
    }
  } catch (err) {
    toast(err.message);
  }
};

$("videoSelectForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const video = await api("/api/videos/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: $("videoPathInput").value,
        youtube_url: $("videoYtInput").value,
      }),
    });
    state.activeVideo = video;
    renderVideoHeader();
    $("videoModal").classList.add("hidden");
    toast("Видео загружено!");
  } catch (err) {
    toast(err.message);
  }
});

loadBootstrap()
  .then(() => {
    if (!state.activeVideo) openVideoModal();
  })
  .catch((err) => toast(`Ошибка загрузки: ${err.message}`));
