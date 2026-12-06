// Sunucu sözleşmesi: docs/ARCHITECTURE.md bölüm 3.6
async function asJson(res) {
  let body = null;
  try { body = await res.json(); } catch { /* boş gövde */ }
  if (!res.ok) {
    const err = new Error(body?.detail || `Sunucu hatası (${res.status})`);
    err.status = res.status;
    err.fields = body?.errors || null;
    throw err;
  }
  return body;
}

export async function createJob(files, mode) {
  const fd = new FormData();
  if (mode) fd.append("mode", mode);
  for (const [name, file] of Object.entries(files)) if (file) fd.append(name, file, file.name);
  let res;
  try {
    res = await fetch("/api/jobs", { method: "POST", body: fd });
  } catch {
    throw new Error("Sunucuya ulaşılamadı. Sunucunun çalıştığından emin olun.");
  }
  return asJson(res);
}

export async function getJob(id) {
  const res = await fetch(`/api/jobs/${id}`, { cache: "no-store" });
  return asJson(res);
}

export async function getModel(id) {
  const [glbRes, toolsRes, reportRes] = await Promise.all([
    fetch(`/api/jobs/${id}/model.glb`, { cache: "no-store" }),
    fetch(`/api/jobs/${id}/tools.json`, { cache: "no-store" }),
    fetch(`/api/jobs/${id}/report.json`, { cache: "no-store" }),
  ]);
  if (!glbRes.ok) throw new Error("Model dosyası alınamadı.");
  if (!toolsRes.ok) throw new Error("Araç tanımları (tools.json) alınamadı.");
  return {
    glb: await glbRes.arrayBuffer(),
    tools: await toolsRes.json(),
    report: reportRes.ok ? await reportRes.json() : {},
  };
}

// Yükleme ekranı ön kontrolü (yüz, açı, netlik). Hata ya da gerçek pipeline yoksa null: yüklemeyi asla engellemez.
export async function checkPhoto(slot, file, signal) {
  const fd = new FormData();
  fd.append("slot", slot);
  fd.append("file", file, file.name);
  try {
    const res = await fetch("/api/check_photo", { method: "POST", body: fd, signal });
    if (!res.ok) return null;
    const body = await res.json();
    return body?.available ? body : null;
  } catch {
    return null;
  }
}
