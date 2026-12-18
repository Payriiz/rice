const fileInput = document.getElementById("fileInput");
const cameraInput = document.getElementById("cameraInput");
const cameraBtn = document.getElementById("cameraBtn");
const dropzone = document.getElementById("dropzone");
const dropzonePlaceholder = document.getElementById("dropzonePlaceholder");
const previewImage = document.getElementById("previewImage");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");
const samplesGrid = document.getElementById("samplesGrid");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const errorState = document.getElementById("errorState");
const resultContent = document.getElementById("resultContent");
const modeBadge = document.getElementById("modeBadge");

const predictedName = document.getElementById("predictedName");
const predictedOrigin = document.getElementById("predictedOrigin");
const shapeGroupBadge = document.getElementById("shapeGroupBadge");
const confidenceValue = document.getElementById("confidenceValue");
const grainCountCaption = document.getElementById("grainCountCaption");
const tipBanner = document.getElementById("tipBanner");
const annotatedImage = document.getElementById("annotatedImage");
const probList = document.getElementById("probList");

const infoSection = document.getElementById("infoSection");
const infoTitleVariety = document.getElementById("infoTitleVariety");
const infoVisual = document.getElementById("infoVisual");
const infoTekstur = document.getElementById("infoTekstur");
const infoTips = document.getElementById("infoTips");
const nutritionList = document.getElementById("nutritionList");
const benefitsList = document.getElementById("benefitsList");
const dishesList = document.getElementById("dishesList");
const similarBlock = document.getElementById("similarBlock");
const similarList = document.getElementById("similarList");

const encyclopediaTabs = document.getElementById("encyclopediaTabs");
const encyclopediaPanel = document.getElementById("encyclopediaPanel");

let selectedFile = null;
let allVarieties = {};

const MODE_LABELS = {
  single_dataset: "Mode: Citra Butir Tunggal",
  grain_segmentation: "Mode: Segmentasi Per Butir",
  dense_fallback: "Mode: Analisis Area Tumpukan",
};

function setSelectedFile(file) {
  selectedFile = file;
  if (!file) {
    previewImage.classList.add("hidden");
    dropzonePlaceholder.classList.remove("hidden");
    predictBtn.disabled = true;
    resetBtn.classList.add("hidden");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewImage.classList.remove("hidden");
    dropzonePlaceholder.classList.add("hidden");
  };
  reader.readAsDataURL(file);
  predictBtn.disabled = false;
  resetBtn.classList.remove("hidden");
}

fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
});

cameraBtn.addEventListener("click", () => cameraInput.click());
cameraInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
});

resetBtn.addEventListener("click", () => {
  fileInput.value = "";
  cameraInput.value = "";
  setSelectedFile(null);
  resultContent.classList.add("hidden");
  infoSection.classList.add("hidden");
  errorState.classList.add("hidden");
  modeBadge.classList.add("hidden");
  emptyState.classList.remove("hidden");
});

async function runPrediction() {
  if (!selectedFile) return;

  emptyState.classList.add("hidden");
  resultContent.classList.add("hidden");
  errorState.classList.add("hidden");
  infoSection.classList.add("hidden");
  loadingState.classList.remove("hidden");
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Terjadi kesalahan saat klasifikasi.");
    renderResult(data);
  } catch (err) {
    errorState.textContent = err.message;
    errorState.classList.remove("hidden");
  } finally {
    loadingState.classList.add("hidden");
    predictBtn.disabled = false;
  }
}

predictBtn.addEventListener("click", runPrediction);

function renderResult(data) {
  const info = data.rice_info;
  predictedName.textContent = info.nama;
  predictedOrigin.textContent = `Asal: ${info.asal}`;
  if (data.shape_group) {
    const ratioText = data.aspect_ratio ? ` • Rasio P/L: ${data.aspect_ratio}×` : "";
    shapeGroupBadge.textContent = `${data.shape_group}${ratioText}`;
    shapeGroupBadge.classList.remove("hidden");
  } else {
    shapeGroupBadge.classList.add("hidden");
  }
  confidenceValue.textContent = `${data.confidence.toFixed(1)}%`;
  grainCountCaption.textContent = `${data.grain_count} butir/area dianalisis`;

  modeBadge.textContent = MODE_LABELS[data.mode] || data.mode;
  modeBadge.classList.remove("hidden");

  if (data.tip) {
    tipBanner.textContent = data.tip;
    tipBanner.classList.remove("hidden");
  } else {
    tipBanner.classList.add("hidden");
  }

  annotatedImage.src = data.annotated_image;

  probList.innerHTML = "";
  data.probabilities.forEach((item) => {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-name">${item.kelas}</span>
      <div class="prob-track">
        <div class="prob-fill" style="width: ${Math.max(item.persentase, 1)}%"></div>
      </div>
      <span class="prob-pct">${item.persentase.toFixed(1)}%</span>
    `;
    probList.appendChild(row);
  });

  // Render Sistem Informasi Jenis Beras
  infoTitleVariety.textContent = info.nama;
  infoVisual.textContent = info.karakteristik_visual;
  infoTekstur.textContent = info.tekstur_masak;
  infoTips.textContent = info.tips_memasak;

  nutritionList.innerHTML = "";
  Object.entries(info.kandungan_gizi).forEach(([key, val]) => {
    const div = document.createElement("div");
    div.className = "nutrition-item";
    const label = key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
    div.innerHTML = `<dt>${label}</dt><dd>${val}</dd>`;
    nutritionList.appendChild(div);
  });

  benefitsList.innerHTML = info.manfaat.map((m) => `<li>${m}</li>`).join("");
  dishesList.innerHTML = info.kecocokan_masakan.map((d) => `<li>${d}</li>`).join("");

  if (info.varietas_serupa?.length) {
    similarList.innerHTML = info.varietas_serupa
      .map((v) => `<div class="similar-card"><strong>${v.nama}</strong><span>${v.perbedaan}</span></div>`)
      .join("");
    similarBlock.classList.remove("hidden");
  } else {
    similarBlock.classList.add("hidden");
  }

  resultContent.classList.remove("hidden");
  infoSection.classList.remove("hidden");
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    samplesGrid.innerHTML = "";
    data.samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.innerHTML = `<img src="${sample.url}" alt="${sample.variety}" /><span>${sample.variety}</span>`;
      btn.addEventListener("click", async () => {
        const imgRes = await fetch(sample.url);
        const blob = await imgRes.blob();
        const file = new File([blob], sample.filename || `${sample.variety}.jpg`, {
          type: blob.type || "image/jpeg",
        });
        setSelectedFile(file);
        await runPrediction();
      });
      samplesGrid.appendChild(btn);
    });
  } catch (err) {
    console.error("Gagal memuat sampel:", err);
  }
}

async function loadEncyclopedia() {
  try {
    const res = await fetch("/api/info");
    const data = await res.json();
    allVarieties = data.varieties || {};
    const keys = Object.keys(allVarieties);
    if (!keys.length) return;

    encyclopediaTabs.innerHTML = "";
    keys.forEach((key, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tab-btn ${idx === 0 ? "active" : ""}`;
      btn.textContent = allVarieties[key].nama;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderEncyclopediaTab(key);
      });
      encyclopediaTabs.appendChild(btn);
    });
    renderEncyclopediaTab(keys[0]);
  } catch (err) {
    console.error("Gagal memuat ensiklopedia:", err);
  }
}

function renderEncyclopediaTab(key) {
  const info = allVarieties[key];
  if (!info) return;
  encyclopediaPanel.innerHTML = `
    <h3 style="margin:0 0 0.35rem;color:var(--burgundy);">${info.nama} — <span style="font-weight:400;color:var(--text-muted);">${info.asal}</span></h3>
    <p style="margin:0 0 0.75rem;">${info.karakteristik_visual}</p>
    <p style="margin:0 0 0.5rem;"><strong>Tekstur Masak:</strong> ${info.tekstur_masak}</p>
    <p style="margin:0;"><strong>Cocok untuk:</strong> ${info.kecocokan_masakan.join(", ")}</p>
  `;
}

loadSamples();
loadEncyclopedia();
