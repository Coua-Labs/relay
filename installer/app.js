"use strict";

const byId = id => document.getElementById(id);
const titles = {auto: "Automatic", solo: "This PC only", shared: "Shared session", guest: "Lend my GPU"};
const stages = {
  checking: "Checking this PC", ready: "Ready to join", invite_ready: "Pairing preview",
  network_action: "Private network setup needed", enrolled: "Enrolled",
  gpu_wait: "Waiting for GPU", planning: "Choosing devices", execution_wait: "Waiting for host selection",
  standby: "On standby", paused: "Lending paused", recovering: "Redistributing unfinished work",
  exporting: "Exporting adapter",
  starting: "Starting job", downloading: "Checking and downloading assets",
  verifying: "Checking CUDA", gpu_ready: "GPU ready", training: "Training",
  waiting: "Waiting for worker", disconnected: "Host unreachable", stopping: "Stopping",
  stopped: "Stopped", error: "Needs attention", complete: "Completed"
};
const configKeys = ["host_assets", "endpoint", "batch", "steps", "port", "cache", "ca", "preload", "jobs",
  "policy", "delivery", "prefetch", "worker_optimization", "gpu_uuid", "gpu_reserve", "gpu_idle", "threshold", "lease_seconds", "cooldown", "yield_gpu"];
let role = "auto";
const manualDevices = new Set();
let planningJob;
let state = {};
let initialized = false;
let showingJob = false;
let submitting = false;
let previewed = "";
let alertTimer;

const fragment = window.location.hash.slice(1);
if (fragment) {
  sessionStorage.setItem("se315-window-key", fragment);
  history.replaceState(null, "", "/");
}
const key = sessionStorage.getItem("se315-window-key") || "";

function visible(id, show) { byId(id).hidden = !show; }
function text(id, value) { byId(id).textContent = value; }
function bytes(value) {
  if (typeof value !== "number") return "—";
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(2)} GiB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MiB`;
  return `${value.toLocaleString()} bytes`;
}

async function api(path, data) {
  const options = {headers: {"X-SE315-Key": key}};
  if (data !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch(`/api/${path}`, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function alertUser(message) {
  clearTimeout(alertTimer);
  text("alert", message);
  visible("alert", Boolean(message));
}

function copyNotice() {
  alertUser("Pairing link copied. Send it privately.");
  alertTimer = setTimeout(() => alertUser(""), 3500);
}

function settings() {
  const fields = configKeys.filter(field => {
    if (field.startsWith("gpu_") || field === "yield_gpu") return role === "guest";
    if (field === "host_assets") return role !== "guest";
    if (["endpoint", "port", "policy", "delivery", "prefetch", "threshold", "lease_seconds", "cooldown"].includes(field)) return hostingShared();
    if (field === "steps" || field === "batch" || field === "jobs") return role !== "guest";
    if (field === "ca") return role === "guest" || hostingShared();
    if (field === "preload") return role === "guest";
    return true;
  });
  return Object.fromEntries(fields.map(field => [field, byId(field).value.trim() ||
    (field === "gpu_uuid" ? state.settings?.guest?.gpu_uuid || "" : "")]));
}

function applySettings() {
  const defaults = {host_assets: state.host_default || "", batch: "8", steps: "2", port: "8871",
    policy: "adaptive", delivery: "bundle", prefetch: "on", worker_optimization: "off", gpu_reserve: "0", gpu_idle: "6", yield_gpu: "off"};
  const saved = state.settings?.[role] || {};
  for (const field of configKeys) if (field !== "gpu_uuid") byId(field).value = saved[field] ?? defaults[field] ?? "";
  byId("gpu_uuid").value = saved.gpu_uuid || "";
  byId("cache").placeholder = role === "guest" ? (state.guest_cache || "") : (state.host_cache || "");
}

function isCheck() { return state.action === "check" || state.action === "preview"; }

function facts(...values) {
  const entries = values.filter(Boolean).map(value => {
    const span = document.createElement("span");
    span.textContent = value;
    return span;
  });
  byId("preset").replaceChildren(...entries);
}

function fixed(batch) { return batch ? `Fixed ${batch / 2} + ${batch / 2}` : "Fixed equal split"; }
function deliveryLabel(mode) {
  return {bundle: "Verified bundles", individual: "Individual requests", legacy: "Individual requests (legacy runtime)"}[mode] || "";
}

function hostingShared() { return role === "auto" || role === "shared"; }

function renderHome() {
  visible("project-panel", role !== "guest");
  if (!byId("project-mode").value && state.project_mode) byId("project-mode").value = state.project_mode;
  document.querySelectorAll(".role").forEach(card => {
    card.setAttribute("aria-pressed", card.dataset.role === role);
    card.disabled = state.busy;
  });
  text("setup-title", titles[role]);
  visible("host-fields", role !== "guest");
  visible("route-fields", hostingShared());
  visible("share-field", hostingShared() && state.windows);
  visible("tailscale", state.windows);
  visible("invite-fields", role === "guest");
  visible("port-field", hostingShared());
  for (const field of ["policy", "delivery", "prefetch"]) visible(`${field}-field`, hostingShared());
  visible("batch-field", role !== "guest");
  visible("steps-field", role !== "guest");
  visible("jobs-field", role !== "guest");
  visible("solo-batch", true);
  visible("threshold-field", role === "auto");
  visible("lease-field", hostingShared());
  visible("cooldown-field", role === "auto");
  visible("ca-field", role === "guest" || hostingShared());
  visible("preload-field", role === "guest");
  visible("check", role === "guest");
  const guestStatus = state.role === "guest" && role === "guest" && isCheck();
  const guestStage = guestStatus && stages[state.stage];
  const guestBatch = guestStatus && state.stage === "invite_ready" ? state.batch : null;
  if (role === "guest") facts(guestBatch ? "Qwen 2.5 0.5B · LoRA" : "Workload supplied by the host",
    guestBatch && `Batch ${guestBatch}`, guestBatch && deliveryLabel(state.delivery));
  else facts("Qwen 2.5 0.5B · LoRA", `Batch ${byId("batch").value}`,
    role === "solo" ? "1 worker · Prefetch on" :
      byId("policy").value === "adaptive" ? "Automatic split" : fixed(Number(byId("batch").value)),
    hostingShared() && deliveryLabel(byId("delivery").value),
    hostingShared() && (byId("prefetch").value === "on" ? "Prefetch one batch" : "Prefetch off"));
  visible("home-status", Boolean(guestStage));
  text("home-status", guestStage || "");
  byId("home-status").dataset.kind = state.stage || "";
  const gpu = guestStatus && state.gpu;
  const devices = role === "guest" ? state.gpus || [] : [];
  const select = byId("gpu_uuid");
  const selected = select.value || state.settings?.guest?.gpu_uuid;
  const before = Array.from(select.options, option => option.value).join(",");
  if (before !== devices.map(device => device.uuid).join(",")) {
    select.replaceChildren(...devices.map(device => new Option(`GPU ${device.index} · ${device.name}`, device.uuid)));
    if (devices.some(device => device.uuid === selected)) select.value = selected;
  }
  visible("gpu-device-field", devices.length > 1);
  visible("gpu-reserve-field", role === "guest");
  visible("gpu-idle-field", role === "guest");
  visible("yield-field", role === "guest");
  const displayGpu = devices.find(device => device.uuid === select.value) || gpu;
  visible("hardware", Boolean(displayGpu));
  if (gpu) text("hardware", `${gpu.name} · ${gpu.free_mib.toLocaleString()} MiB VRAM free · ${bytes(state.cache_free)} cache space · ${bytes(state.docker?.free)} Docker space`);
  visible("guest-help", Boolean(guestStatus && state.message));
  if (guestStatus) text("guest-help", state.message || "");
  visible("pair-preview", Boolean(guestBatch && state.pairing_host));
  if (guestBatch && state.pairing_host) {
    text("pair-preview", `Host ${state.pairing_host} · ${state.maximum} updates · Estimated download ${bytes(state.expected_download)} · Expires ${new Date(state.pairing_expires * 1000).toLocaleString()}`);
  }
  visible("device-share", guestStatus && state.stage === "network_action" && state.device_share_available);
  visible("rejoin", role === "guest" && state.has_guest_enrollment && !state.busy && state.stage !== "complete");
  const confirmed = role === "guest" && previewed && byId("invite").value.trim() === previewed && state.stage === "invite_ready";
  text("start", role === "solo" ? "Start training" : hostingShared() ? "Open session" : confirmed ? "Lend when free" : "Preview pairing");
  byId("start").disabled = state.busy || submitting || (role === "guest" && !byId("invite").value.trim());
  byId("check").disabled = state.busy || submitting;
}

function renderExecution() {
  const execution = state.execution;
  visible("execution-panel", Boolean(execution));
  if (!execution) return;
  if (planningJob !== state.job) {
    manualDevices.clear();
    planningJob = state.job;
  }
  const plan = execution.plan;
  const planning = state.stage === "planning" && !plan;
  const canManage = execution.elastic && plan && state.busy && state.stage !== "complete";
  const duration = seconds => seconds >= 60 ? `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s` : `${Math.round(seconds)}s`;
  text("execution-title", plan ? `Using ${plan.selected.length} of ${execution.devices.length} reported devices` : "Available devices");
  const estimate = !plan ? (execution.elastic ? "Start whenever you’re ready. Guests can join during training." : "Start whenever you’re ready.")
    : plan.seconds == null ? "Estimated completion unavailable. Compatible timing data is insufficient."
      : `Estimated completion ${duration(plan.seconds)} · range ${plan.range.map(duration).join("–")}${plan.saved_seconds > 0 ? ` · estimated savings ${duration(plan.saved_seconds)} (${(plan.improvement * 100).toFixed(0)}%)` : ""}`;
  const recent = report?.id === state.run_id ? report.updates.at(-1) : null;
  const unit = recent?.work_unit || plan?.admission?.work_unit || (state.workload === "pytorch-supervised" ? "examples" : "targets");
  const localEstimate = plan?.alternatives?.find(option => option.workers.length === 1)?.seconds;
  const metrics = [
    localEstimate != null && `Estimated local completion ${duration(localEstimate)}`,
    plan?.admission?.gradient_wire_bytes != null && `Gradient upload per worker ${bytes(plan.admission.gradient_wire_bytes)}`,
    recent?.communication_seconds != null && `Last update transfer ${fmt(recent.communication_seconds, 3)}s`,
    recent?.communication_seconds > recent?.seconds / 2 && "Transfer exceeded half the last update time",
    state.stage !== "complete" && execution.estimated_remaining_seconds != null && `Estimated remaining ${duration(execution.estimated_remaining_seconds)}`,
    execution.throughput != null && `${Math.round(execution.throughput)} ${unit}/s last update`,
    state.execution_elapsed != null && `Measured elapsed ${duration(state.execution_elapsed)}`
  ].filter(Boolean);
  text("execution-estimate", [estimate, ...metrics].join(" · "));
  visible("membership-history", Boolean(execution.events?.length));
  byId("membership-events").replaceChildren(...(execution.events || []).map(event => {
    const item = document.createElement("li");
    item.textContent = `Update ${event.step + 1} · ${event.reason}`;
    return item;
  }));
  const label = r => r === "host" ? "This PC" : `Guest ${r.slice(5) || 1}`;
  byId("execution-devices").replaceChildren(...execution.devices.map(device => {
    const item = document.createElement("li");
    const caption = document.createElement("label");
    if (planning && execution.mode === "manual" && device.role !== "host") {
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.disabled = !device.ready;
      if (!device.ready) manualDevices.delete(device.role);
      checkbox.checked = manualDevices.has(device.role);
      checkbox.addEventListener("change", () => checkbox.checked ? manualDevices.add(device.role) : manualDevices.delete(device.role));
      caption.append(checkbox);
    }
    const split = execution.allocation?.split || plan?.split || {};
    const count = split[device.role];
    const assigned = Object.values(split).reduce((sum, size) => sum + size, 0);
    const stateLabel = plan ? count ? `Selected · ${(count * 100 / assigned).toFixed(0)}% of this batch` : "Standby"
      : device.ready ? "Available" : "Waiting for GPU";
    const lifecycle = {disconnected: "Temporarily disconnected", unavailable: "GPU unavailable", paused: "Paused by owner",
      stalled: "Stalled", stopped: "Stopped by owner", revoked: "Revoked", profiling: "Preparing GPU", waiting: "Waiting for GPU"};
    const description = lifecycle[device.lifecycle] || stateLabel;
    const client = state.clients?.[device.role];
    const free = client?.free_vram_mib ?? device.free_mib;
    const total = client?.total_vram_mib ?? device.total_mib;
    const performance = report?.id === state.run_id ? report.updates.at(-1)?.workers[device.role] : null;
    const age = client?.observed_unix == null ? null : Math.max(0, Date.now() / 1000 - client.observed_unix);
    caption.append([label(device.role), device.name, description,
      count != null && count + " examples", free != null && total != null && free + "/" + total + " MiB free",
      device.rtt != null && Math.round(device.rtt * 1000) + " ms RTT",
      (performance?.work_units_per_compute_second ?? performance?.targets_per_compute_second) != null &&
        fmt(performance.work_units_per_compute_second ?? performance.targets_per_compute_second) + " " + unit + "/s",
      age != null && "Seen " + formatDuration(age) + " ago"].filter(Boolean).join(" · "));
    item.append(caption);
    if (canManage && device.role !== "host" && !["revoked", "stopped"].includes(device.lifecycle)) {
      const addAction = (message, data, parent = item) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "quiet";
        button.textContent = message;
        button.addEventListener("click", async () => {
          if (data.action === "revoke" && !window.confirm("Revoke this device’s access to the job?")) return;
          try { state = await api("execution-control", {...data, role: device.role}); render(); }
          catch (error) { alertUser(error.message); }
        });
        parent.append(" ", button);
      };
      if (execution.mode === "manual") addAction(count ? "Remove from training" : "Allow to train", {action: "allow", allowed: !count});
      {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Enrollment";
        details.append(summary);
        addAction("Revoke access", {action: "revoke"}, details);
        item.append(details);
      }
    }
    return item;
  }));
  visible("execution-start", planning);
  visible("execution-why", Boolean(plan));
  const reasons = Object.entries(plan?.reasons || {});
  byId("execution-reasons").replaceChildren(...(reasons.length ? reasons.map(([r, reason]) => `${label(r)} · ${reason}`)
    : [execution.mode === "manual" ? "The host selected this device group." : "The selected group had the best supported estimate after the minimum benefit and uncertainty checks."])
    .map(reason => Object.assign(document.createElement("li"), {textContent: reason})));
}

function renderJob() {
  renderExecution();
  const jobRole = state.role || role;
  const terminal = ["complete", "stopped", "error"].includes(state.stage);
  text("job-title", titles[jobRole]);
  const policy = {solo: "1 worker · Prefetch on", equal: fixed(state.batch), adaptive: "Automatic split", fixed: "Fixed allocation"}[state.policy];
  text("job-subline", [(state.model || "Qwen2.5-0.5B") + " · LoRA", state.batch && `Batch ${state.batch}`, policy,
    deliveryLabel(state.delivery), jobRole !== "solo" && state.delivery && (state.prefetch ? "Prefetch one batch" : "Prefetch off")]
    .filter(Boolean).join("  ·  "));
  byId("stage").dataset.kind = state.stage || "";
  text("stage", stages[state.stage] || "Opening job");
  visible("notebook-job", Boolean(state.project_id || (jobRole === "guest" && state.dataset_fingerprint)));
  if (state.project_id || state.dataset_fingerprint) {
    text("notebook-job", [
      (state.coordinator_job || (jobRole === "guest" && state.job)) && `Job ${state.coordinator_job || state.job}`,
      state.dataset_fingerprint && `Submitted data ${state.dataset_fingerprint.slice(0, 12)}`,
      state.adapter_path && `Adapter ${state.adapter_path}`
    ].filter(Boolean).join(" · "));
  }
  text("commit-label", "Committed updates");
  text("commits", state.step || 0);
  text("maximum", state.maximum ? `/ ${state.maximum}` : "");
  byId("progress").max = state.maximum || 1;
  byId("progress").value = state.step || 0;

  const clients = state.clients || {};
  const identities = (state.execution?.plan?.selected || ["host", "guest"]).map(r => clients[r]?.gpu_uuid).filter(Boolean);
  const sameGpu = identities.length > new Set(identities).size;
  text("topology", sameGpu ? "Workers sharing a physical GPU" : jobRole === "solo" ? "Local GPU" : "");
  const roles = jobRole === "solo" ? ["host"] : jobRole === "guest" ? [state.lending_role || "guest"]
    : state.execution ? state.execution.plan?.selected || [] : ["host", "guest"];
  const names = {host: jobRole === "solo" ? "Local worker" : "Host", guest: jobRole === "guest" ? "Your GPU" : "Guest"};
  const pending = state.pending || [];
  const connected = client => Boolean(client?.observed_unix && Date.now() / 1000 - client.observed_unix < 12 &&
                                      !["left", "error", "complete"].includes(client.phase));
  byId("workers").replaceChildren(...roles.map(workerRole => {
    const client = clients[workerRole];
    const allocation = state.last_allocation?.[workerRole];
    const container = document.createElement("div");
    container.className = "worker";
    const title = document.createElement("strong");
    title.textContent = jobRole === "guest" ? "Your GPU" : names[workerRole] || workerRole;
    const count = document.createElement("span");
    count.className = "allocation";
    count.textContent = allocation === undefined ? "—" : `${allocation} examples last update`;
    const detail = document.createElement("small");
    const condition = state.stage === "standby" ? "Connected · On standby"
      : state.stage === "complete" ? "Finished" : terminal ? "Stopped"
      : pending.includes(workerRole) ? "Receipt received" : connected(client)
        ? ({preflight:"Connected, waiting for GPU", verifying:"Checking CUDA", Ready:"GPU ready", running:"Training"}[client.phase] || "Connected")
        : client?.phase === "left" ? "Disconnected" : "Waiting to connect";
    const gpuName = client?.gpu_name || (workerRole === (jobRole === "guest" ? state.lending_role || "guest" : "host") && state.gpu?.name);
    const countDone = jobRole === "guest" ? state.guest_participation?.committed_receipts : state.execution?.contributions?.[workerRole];
    detail.textContent = [condition, gpuName, countDone != null && `${countDone} committed contributions`].filter(Boolean).join(" · ");
    container.append(title, count, detail);
    return container;
  }));
  const history = state.allocation_history || [];
  const decision = state.scheduler_decision || history.at(-1);
  const historyShown = ["shared", "auto"].includes(jobRole) && (decision || history.length);
  visible("history", Boolean(historyShown));
  if (historyShown) {
    text("decision", {warming: "Warming up on committed updates", kept: "Kept the previous split",
      changed: "Adjusted the split using measured work", fixed: "Fixed equal split"}[decision?.decision] || decision?.reason || "");
    byId("history-list").replaceChildren(...history.map(entry => {
      const item = document.createElement("li");
      const amounts = Object.entries(entry.split).map(([device, examples]) => `${names[device] || device} ${examples}`);
      item.textContent = [`Step ${entry.step}`, ...amounts].join(" · ");
      return item;
    }));
  }
  const lendingRole = state.lending_role || "guest";
  const last = state.last_inputs?.[lendingRole];
  const preview = state.prefetched?.[lendingRole];
  visible("input-source", jobRole === "guest" && state.stage !== "standby" && Boolean(state.delivery));
  if (jobRole === "guest" && state.delivery) {
    const name = {bundle: "Verified bundle", individual: "Individual requests", cache: "Verified cache"}[last?.mode];
    text("input-method", name ? `Last committed update · ${name}` :
      state.delivery === "legacy" ? "Individual requests · legacy runtime" :
      preview ? `Prefetched step ${preview.prefetch_step} · awaiting commit` : "Delivery appears after the first committed update.");
    visible("input-details", Boolean(last?.mode));
    if (last?.mode) text("input-metrics", `${last.requests} input request(s) · ${bytes(last.bytes)} · ${(last.wait_seconds || 0).toFixed(3)} s exposed input wait`);
  }
  let message = state.message || "";
  if (state.stage === "waiting") {
    if (jobRole === "guest") message = "Your receipt was accepted. Waiting for the host or the other receipt.";
    else if (connected(clients.guest) && clients.guest.phase === "preflight")
      message = "Guest connected, waiting for GPU. This update needs the guest receipt.";
    else message = connected(clients.guest) ? "Host receipt accepted. Waiting for the guest receipt."
      : "Waiting for the guest to connect or rejoin. They can use the same invite.";
  }
  if (state.execution?.recovering) message = "A worker left. Redistributing the same unfinished update.";
  if (state.execution?.elastic && state.execution.active?.length === 0 && state.stage !== "complete") message = "Waiting for an available GPU. Your progress is saved.";
  if (state.stage === "training" && !state.execution?.recovering) message = jobRole === "solo" ? "The local worker is processing the current update."
    : "The worker is processing the current update.";
  if (state.stage === "gpu_ready") message = "CUDA smoke passed. Connecting the worker.";
  const injected = Object.entries(state.last_inputs || {}).filter(([, data]) => data.injected_seconds > 0);
  if (injected.length) message += " Injected test slowdown: " +
    injected.map(([role, data]) => `${role} ${data.injected_seconds.toFixed(2)} s`).join(", ") + ".";
  text("message", message);
  const loading = state.stage === "downloading" && state.total_assets;
  visible("download", Boolean(loading));
  if (loading) {
    const progressed = Math.min(state.total_assets, (state.assets_checked || 0) + (state.asset_received || 0));
    text("download-file", state.asset || "Checking cached files");
    byId("download-progress").max = state.total_assets;
    byId("download-progress").value = progressed;
    text("download-text", `${bytes(state.total_assets - progressed)} remaining of ${bytes(state.total_assets)}`);
  }
  visible("checkpoint", Boolean(state.checkpoint));
  text("checkpoint-path", state.checkpoint || "");
  byId("open-checkpoint").disabled = !state.step && !["stopped", "complete"].includes(state.stage);
  visible("auto-pause-note", Boolean(state.auto_pause_note));
  text("auto-pause-note", state.auto_pause_note || "");
  visible("pause-lending", Boolean(state.elastic_lending && state.busy && !terminal));
  text("pause-lending", state.stage === "paused" ? "Resume lending" : "Pause lending");
  visible("gpu-now", jobRole === "guest" && state.stage === "gpu_wait" && state.manual_gpu_start);
  visible("stop", state.busy && !terminal);
  byId("stop").disabled = state.stage === "stopping";
  text("stop", jobRole === "guest" ? "Stop lending" : "Stop job");
  const pairing = state.pairing_state;
  const canPair = ["shared", "auto"].includes(jobRole) && state.invite_available && !terminal && (!state.execution?.plan || state.execution.elastic);
  visible("copy", canPair && !["enrolled", "full"].includes(pairing?.state));
  visible("regenerate", canPair && ["active", "expired", "revoked"].includes(pairing?.state));
  visible("revoke", canPair && pairing?.state === "active");
  visible("device-share-job", jobRole === "guest" && state.stage === "network_action" && state.device_share_available);
  visible("pairing-expiry", canPair && Boolean(pairing?.state && pairing.state !== "unused"));
  if (pairing) text("pairing-expiry", pairing.state === "active"
    ? `Unused pairing link expires ${new Date(pairing.expires * 1000).toLocaleString()}.`
    : pairing.state === "enrolled" ? "Guest slot enrolled." : `Pairing link ${pairing.state}.`);
  visible("resume", state.can_resume);
  visible("enrolled-note", jobRole === "guest" && state.enrolled);
  text("resume", jobRole === "guest" ? "Rejoin saved job" : "Resume job");
  visible("background", state.busy && !terminal);
}


let report = null;
let reportKey = "";
let reportPending = false;
let deviceSamples = [];
let sampleRun = null;
const formatDuration = seconds => Number.isFinite(seconds)
  ? seconds >= 60 ? Math.floor(seconds / 60) + "m " + Math.floor(seconds % 60) + "s" : Math.floor(seconds) + "s"
  : "Unavailable";
const fmt = (number, digits = 0) => Number.isFinite(number) ? number.toFixed(digits) : "Unavailable";

function chart(id, series, unit = "") {
  const canvas = byId(id);
  const ctx = canvas.getContext("2d");
  const colors = ["#146653", "#285d9c", "#9c4a24", "#7e4b96", "#4d681d", "#9c3257", "#42696d", "#684f3e"];
  const entries = Object.entries(series).filter(([, values]) => values.some(Number.isFinite));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#536774";
  if (!entries.length) {
    ctx.fillText("No measurements available", 10, 32);
    canvas.setAttribute("aria-label", "No measurements available");
    return;
  }
  const all = entries.flatMap(([, values]) => values.filter(Number.isFinite));
  const low = Math.min(...all);
  const high = Math.max(...all);
  const last = entries.map(([label, values]) => label + " " + fmt(values.at(-1), 2) + unit);
  canvas.setAttribute("aria-label", last.join(", "));
  const left = 57, right = 421, bottom = 93, top = 16;
  ctx.fillText(fmt(high, 1) + unit, 3, top + 4);
  ctx.fillText(fmt(low, 1) + unit, 3, bottom + 4);
  ctx.strokeStyle = "#d8e3e6";
  ctx.strokeRect(left, top, right - left, bottom - top);
  entries.forEach(([name, values], index) => {
    ctx.fillStyle = ctx.strokeStyle = colors[index % colors.length];
    ctx.lineWidth = 2;
    let previous = null;
    values.forEach((value, offset) => {
      if (!Number.isFinite(value)) { previous = null; return; }
      const x = values.length === 1 ? left + 8 : left + offset * (right - left) / (values.length - 1);
      const y = high === low ? (top + bottom) / 2 : bottom - (value - low) * (bottom - top) / (high - low);
      if (previous) {
        ctx.beginPath();
        ctx.moveTo(...previous);
        ctx.lineTo(x, y);
        ctx.stroke();
      }
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
      previous = [x, y];
    });
    ctx.fillText(name, left + (index % 5) * 68, 110 + Math.floor(index / 5) * 16);
  });
}

function renderMetrics() {
  const active = state.run_id && report?.id === state.run_id ? report : null;
  visible("training-metrics", Boolean(state.run_id));
  if (!state.run_id) return;
  if (sampleRun !== state.run_id) {
    deviceSamples = [];
    sampleRun = state.run_id;
  }
  const hardware = Object.entries(state.clients || {}).filter(([, client]) => client.sampled_unix)
    .map(([role, client]) => ({role, stamp: client.sampled_unix, utilization: client.utilization,
      free_mib: client.free_vram_mib, total_mib: client.total_vram_mib}));
  if (!hardware.some(device => device.role === "host") && state.gpu?.sampled_unix) {
    hardware.push({...state.gpu, role: "host", stamp: state.gpu.sampled_unix});
  }
  const stamp = hardware.map(device => device.stamp).join(",");
  if (state.busy && hardware.length && (deviceSamples.length === 0 || deviceSamples.at(-1).stamp !== stamp)) {
    deviceSamples.push({stamp, hardware});
    if (deviceSamples.length > 120) deviceSamples.shift();
  }
  const points = active?.updates || [];
  const last = points.at(-1);
  const remaining = state.maximum == null ? null : Math.max(0, state.maximum - (state.step || 0));
  const running = !state.busy ? 0 : state.execution?.active?.length ?? (state.stage === "training"
    ? Object.values(state.clients || {}).filter(client => ["running", "training"].includes(client.phase)).length : null);
  text("metrics-run", state.run_id);
  const fields = {
    Model: active?.model || state.model || "Qwen/Qwen2.5-0.5B",
    Dataset: active?.dataset || (state.project_id ? "Notebook submission" : "Built-in Qwen reference dataset"),
    "Global batch": state.batch ?? active?.training?.global_batch,
    ...(active?.training?.optimizer ? {Optimizer: active.training.optimizer.toUpperCase()} : {}),
    ...(active?.training?.loss ? {"Loss": active.training.loss.replaceAll("_", " ")} : {}),
    ...(state.trainable_parameters == null ? {} : {
      "Trainable parameters": state.trainable_parameters.toLocaleString(),
      "Model parameter memory": (state.parameter_bytes / 2 ** 20).toFixed(1) + " MiB"
    }),
    ...(state.required_vram_bytes == null ? {} : {
      "GPU preflight peak": (state.required_vram_bytes / 2 ** 20).toFixed(1) + " MiB"
    }),
    "Completed updates": state.step || 0,
    "Remaining updates": remaining,
    Elapsed: active?.started_at ? formatDuration((active.finished_at || Date.now() / 1000) - active.started_at) : null,
    "Estimated remaining": remaining === 0 ? "0s" : formatDuration(state.execution?.estimated_remaining_seconds),
    "Active GPUs": running,
    "Latest commit": state.step || null,
    "Training loss": fmt(last?.training_loss, 4),
    ...(active?.held_out_loss == null ? {} : {
      [active.training?.loss === "mse" && active.training?.reduction !== "sum" ? "Held-out MSE" : "Held-out loss"]:
        fmt(active.held_out_loss, 4)
    }),
    ...(active?.held_out_metrics?.accuracy == null ? {} : {"Held-out accuracy": fmt(active.held_out_metrics.accuracy * 100) + "%"}),
    ...(active?.held_out_metrics?.mae == null ? {} : {"Held-out MAE": fmt(active.held_out_metrics.mae, 4)}),
    ...(active?.held_out_metrics?.rmse == null ? {} : {"Held-out RMSE": fmt(active.held_out_metrics.rmse, 4)}),
    ...(active?.perplexity == null ? {} : {"Held-out perplexity": fmt(active.perplexity, 3)}),
    ...(last?.communication_seconds == null ? {} : {"Communication per update": fmt(last.communication_seconds, 3) + " s"}),
    ...(last?.gradient_sync_seconds == null ? {} : {"Gradient exchange": fmt(last.gradient_sync_seconds, 3) + " s"}),
    ...(last?.work_unit
      ? {"Work per second": (fmt(last.work_units_per_second) ?? "") + " " + last.work_unit + "/s"}
      : last?.valid_targets != null ? {"Targets per second": fmt(last.targets_per_second)} : {}),
    ...Object.fromEntries(Object.entries(active?.held_out_metrics || {})
      .filter(([name, value]) => !["accuracy", "mae", "rmse"].includes(name) && Number.isFinite(value))
      .map(([name, value]) => ["Held-out " + name.replaceAll("_", " "), fmt(value, 4)])),
  };
  byId("metrics-summary").replaceChildren(...Object.entries(fields).map(([name, value]) => {
    const item = document.createElement("div");
    item.append(Object.assign(document.createElement("dt"), {textContent: name}),
      Object.assign(document.createElement("dd"), {textContent: value ?? "Unavailable"}));
    return item;
  }));
  visible("metrics-empty", !last);
  visible("metrics-charts", Boolean(last));
  if (!last) return;
  const validation = points.map(point => point.evaluation?.loss);
  chart("loss-chart", {Training: points.map(point => point.training_loss),
    ...(validation.some(Number.isFinite) ? {Validation: validation} : {})});
  const unit = last.work_unit || (last.valid_targets == null ? "examples" : "targets");
  text("work-caption", `${unit[0].toUpperCase() + unit.slice(1)} per second`);
  text("worker-caption", `Worker ${unit} per compute second`);
  chart("throughput-chart", {[unit]: points.map(point => point.work_units_per_second ?? point.targets_per_second)});
  const label = role => role === "host" ? "This PC" : "Guest " + (role.slice(5) || "1");
  const roles = [...new Set(points.flatMap(point => Object.keys(point.workers)))].sort();
  const series = field => Object.fromEntries(roles.map(role =>
    [label(role), points.map(point => point.workers[role]?.[field])]));
  chart("worker-chart", series(last.work_unit ? "work_units_per_compute_second" : "targets_per_compute_second"));
  chart("allocation-chart", series("examples"));
  chart("transfer-chart", series("transfer_seconds"), "s");
  const devices = [...new Set(deviceSamples.flatMap(sample => sample.hardware.map(device => device.role)))].sort();
  const readings = convert => Object.fromEntries(devices.map(role =>
    [label(role), deviceSamples.map(sample => convert(sample.hardware.find(device => device.role === role)))]));
  chart("utilization-chart", readings(device => device?.utilization), "%");
  chart("memory-chart", readings(device => device?.total_mib != null && device?.free_mib != null
    ? (device.total_mib - device.free_mib) / 1024 : null), " GiB");
}

function renderReports() {
  const select = byId("report-job");
  const history = state.history || [];
  visible("job-reports", Boolean(history.length));
  const version = JSON.stringify(history);
  if (select.dataset.version === version) return;
  select.dataset.version = version;
  const selected = select.value;
  select.replaceChildren(...history.map(job => Object.assign(document.createElement("option"), {
    value: job.id, textContent: [job.model || job.dataset, job.status,
      (job.started_at || job.submitted_at) && new Date((job.started_at || job.submitted_at) * 1000).toLocaleString()].filter(Boolean).join(" · ")
  })));
  if (history.some(job => job.id === selected)) select.value = selected;
  const compare = byId("compare-job");
  const against = compare.value;
  compare.replaceChildren(new Option("Select another run", ""), ...[...select.options].map(option => option.cloneNode(true)));
  if (history.some(job => job.id === against)) compare.value = against;
}

async function refreshReport() {
  const id = state.run_id;
  const nextKey = [id, state.step, state.busy, state.checkpoint].join("/");
  if (!id || reportKey === nextKey || reportPending) return;
  reportPending = true;
  try {
    const current = await api("report/" + id);
    if (state.run_id === id) {
      report = current;
      reportKey = nextKey;
      renderMetrics();
    }
  } catch (error) {
    if (!state.busy) alertUser(error.message);
  } finally { reportPending = false; }
}

async function checkStorage() {
  const button = byId("check-storage");
  const message = byId("storage-message");
  button.disabled = true;
  visible("storage-message", true);
  message.textContent = "Checking local hardware, Docker, and app storage…";
  try {
    const report = await api("storage", {role, host_assets: byId("host_assets").value, jobs: byId("jobs").value});
    const checks = Object.entries(report.checks);
    const totals = Object.entries(report.storage).map(([name, size]) =>
      [name, size == null ? "Unavailable" : bytes(size)]);
    byId("storage-result").replaceChildren(...[...checks, ...totals].map(([name, value]) => {
      const item = document.createElement("div");
      item.append(Object.assign(document.createElement("dt"), {textContent: name}),
        Object.assign(document.createElement("dd"), {textContent: value}));
      return item;
    }));
    message.textContent = "Checked at " + new Date(report.checked_at * 1000).toLocaleTimeString();
    visible("clean-storage", Boolean(report.reclaimable));
  } catch (error) {
    message.textContent = error.message;
    visible("clean-storage", false);
  } finally {
    button.disabled = false;
  }
}

byId("check-storage").addEventListener("click", checkStorage);
byId("clean-storage").addEventListener("click", async () => {
  if (!window.confirm("Remove the downloaded worker archive from this app’s default cache? The installed runtime will remain available.")) return;
  const button = byId("clean-storage");
  button.disabled = true;
  try {
    const result = await api("storage-clean", {});
    await checkStorage();
    text("storage-message", "Reclaimed " + bytes(result.reclaimed) + ".");
  } catch (error) { alertUser(error.message); }
  finally { button.disabled = false; }
});

async function downloadReport(format) {
  const name = byId("report-job").value;
  try {
    const response = await fetch("/api/report/" + name + "." + format, {headers: {"X-SE315-Key": key}});
    if (!response.ok) throw new Error((await response.json()).error);
    const url = URL.createObjectURL(await response.blob());
    const link = Object.assign(document.createElement("a"), {href: url, download: name + "." + format});
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (error) { alertUser(error.message); }
}
for (const format of ["json", "csv"]) {
  byId("report-" + format).addEventListener("click", () => downloadReport(format));
}

byId("report-artifact").addEventListener("click", async () => {
  try { await api("report-artifact", {id: byId("report-job").value}); }
  catch (error) { alertUser(error.message); }
});

byId("report-compare").addEventListener("click", async () => {
  const selected = byId("report-job").value;
  const against = byId("compare-job").value;
  if (!against || selected === against) return alertUser("Choose two different training runs.");
  try {
    const runs = await Promise.all([selected, against].map(id => api("report/" + id + ".summary")));
    byId("report-comparison").replaceChildren(...runs.map(run => {
      const item = document.createElement("section");
      const title = document.createElement("h3");
      title.textContent = run.model || run.id;
      const metrics = run.metrics || {};
      const values = {
        Status: run.status,
        Updates: metrics.committed_updates,
        "Elapsed time": formatDuration(run.elapsed_seconds),
        "Final training loss": fmt(metrics.final_training_loss, 4),
        "Held-out loss": fmt(run.held_out_loss, 4),
        "Useful work rate": metrics.work_units_per_second == null ? null
          : `${fmt(metrics.work_units_per_second)} ${metrics.work_unit}/s`,
        "Peak worker VRAM": metrics.peak_reserved_vram_bytes == null ? null : bytes(metrics.peak_reserved_vram_bytes),
        "Recovery events": run.recovery_events?.length || 0,
      };
      const details = document.createElement("dl");
      details.className = "metric-grid";
      for (const [label, value] of Object.entries(values)) {
        if (value == null) continue;
        const field = document.createElement("div");
        field.append(Object.assign(document.createElement("dt"), {textContent: label}),
          Object.assign(document.createElement("dd"), {textContent: value}));
        details.append(field);
      }
      item.append(title, details);
      return item;
    }));
  } catch (error) { alertUser(error.message); }
});

function renderQueue() {
  const jobs = state.queue || [];
  visible("job-queue", jobs.length > 0);
  text("queue-summary", jobs.length === 1 ? "1 notebook job waiting" : jobs.length + " notebook jobs waiting");
  const list = byId("queue-list");
  const ids = jobs.map(job => job.id).join(",");
  if (list.dataset.ids === ids) return;
  list.dataset.ids = ids;
  list.replaceChildren(...jobs.map(job => {
    const item = document.createElement("li");
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "quiet";
    cancel.textContent = "Cancel";
    cancel.setAttribute("aria-label", "Cancel queued job " + job.id);
    cancel.addEventListener("click", async () => {
      cancel.disabled = true;
      try {
        state = await api("project-cancel", {id: job.id});
        render();
      } catch (error) {
        alertUser(error.message);
        cancel.disabled = false;
      }
    });
    item.append((job.model || job.id) + " ", cancel);
    return item;
  }));
}

function render() {
  renderQueue();
  renderReports();
  visible("home", !showingJob);
  visible("job-screen", showingJob);
  visible("top-action", showingJob || (state.stage && !isCheck()));
  const active = state.busy && state.stage !== "complete";
  const activity = state.stage === "planning" ? "Session is open" : state.stage === "standby" ? "On standby" : "Job is running";
  text("top-action", showingJob ? (active ? activity : "Back to setup") : "Open current job");
  byId("top-action").disabled = showingJob && active;
  if (showingJob) { renderJob(); renderMetrics(); } else renderHome();
}

async function poll() {
  try {
    const next = await api("status");
    if (next.project_id && next.project_id !== state.project_id) {
      showingJob = true;
      role = next.role;
    }
    state = next;
    if (!initialized) {
      initialized = true;
      role = state.settings?.role || state.role || "auto";
      showingJob = Boolean(state.stage && !isCheck());
      applySettings();
      if (state.release?.version) text("app-version", "Training " + state.release.version);
      byId("setup-checks").open = !state.host_default && !state.has_guest_enrollment && !state.busy;
    }
    render();
    if (showingJob) void refreshReport();
  } catch (error) { alertUser(error.message); }
  setTimeout(poll, 750);
}

async function start(action) {
  if (submitting) return;
  submitting = true;
  alertUser("");
  render();
  const invite = byId("invite").value.trim();
  try {
    state = await api("start", {role, action, settings: settings(),
      share: hostingShared() ? byId("device-share-link").value.trim() : undefined,
      invite: role === "guest" && action !== "check" ? invite : undefined});
    if (action === "preview") previewed = invite;
    if (action === "start" || action === "resume") {
      showingJob = true;
      byId("invite").value = "";
      byId("device-share-link").value = "";
      previewed = "";
    }
  } catch (error) { alertUser(error.message); }
  finally { submitting = false; render(); }
}

document.querySelectorAll(".role").forEach(card => card.addEventListener("click", async () => {
  role = card.dataset.role;
  previewed = "";
  byId("invite").value = "";
  byId("advanced").open = false;
  applySettings();
  alertUser("");
  render();
  try { state = await api("role", {role}); render(); }
  catch (error) { alertUser(error.message); }
  if (role === "guest" && !(state.role === "guest" && ["ready", "invite_ready"].includes(state.stage))) start("check");
}));

byId("top-action").addEventListener("click", () => {
  showingJob = !showingJob;
  if (showingJob) role = state.role || role;
  render();
});
byId("job-form").addEventListener("submit", event => {
  event.preventDefault();
  start(role === "guest" && !(previewed && byId("invite").value.trim() === previewed &&
        state.stage === "invite_ready") ? "preview" : "start");
});
let pasteTimer;
byId("invite").addEventListener("input", () => {
  render();
  clearTimeout(pasteTimer);
  const value = byId("invite").value.trim();
  if (!value.startsWith("se315-pair:") || value.length < 80 || value === previewed) return;
  const previewWhenReady = () => {
    if (role !== "guest" || byId("invite").value.trim() !== value || value === previewed) return;
    if (state.busy || submitting) pasteTimer = setTimeout(previewWhenReady, 350);
    else start("preview");
  };
  pasteTimer = setTimeout(previewWhenReady, 300);
});
for (const field of ["batch", "policy", "delivery", "prefetch"]) byId(field).addEventListener("change", render);
byId("pause-lending").addEventListener("click", async () => {
  try { state = await api("lending-pause", {}); render(); }
  catch (error) { alertUser(error.message); }
});
byId("execution-start").addEventListener("click", async () => {
  byId("execution-start").disabled = true;
  try { state = await api("execution-start", {manual: [...manualDevices]}); render(); }
  catch (error) { alertUser(error.message); }
  finally { byId("execution-start").disabled = false; }
});
byId("check").addEventListener("click", () => start("check"));
byId("resume").addEventListener("click", () => start("resume"));
byId("rejoin").addEventListener("click", () => start("resume"));
for (const id of ["device-share", "device-share-job"]) byId(id).addEventListener("click", async () => {
  try { await api("device-share", {invite: byId("invite").value.trim()}); }
  catch (error) { alertUser(error.message); }
});
byId("tailscale").addEventListener("click", () => { byId("endpoint").value = "T"; });
byId("stop").addEventListener("click", async () => {
  try { state = await api("stop", {}); render(); }
  catch (error) { alertUser(error.message); }
});
byId("browse").addEventListener("click", async () => {
  try {
    const result = await api("folder", {});
    if (result.folder) byId("host_assets").value = result.folder;
  } catch (error) { alertUser(error.message); }
});
byId("open-checkpoint").addEventListener("click", async () => {
  try { await api("checkpoint", {}); }
  catch (error) { alertUser(error.message); }
});
function copyPairing(action) {
  return async () => {
  let setupError = null;
  try {
    const write = navigator.clipboard.write([new ClipboardItem({
      "text/plain": api("invite", {action}).then(result => {
        state.pairing_state = result.pairing_state;
        return new Blob([result.invite], {type: "text/plain"});
      }).catch(error => { setupError = error; throw error; })
    })]);
    await write;
    copyNotice();
  } catch (error) { alertUser(setupError?.message || "Allow clipboard access and click Copy pairing link again."); }
  };
}
byId("copy").addEventListener("click", copyPairing("copy"));
byId("regenerate").addEventListener("click", copyPairing("generate"));
byId("revoke").addEventListener("click", async () => {
  try {
    const result = await api("invite", {action: "revoke"});
    state.pairing_state = result.pairing_state;
    alertUser("Unused pairing link revoked.");
    render();
  } catch (error) { alertUser(error.message); }
});
poll();

byId("gpu_uuid").addEventListener("change", render);
byId("gpu-now").addEventListener("click", async () => {
  try { await api("gpu-now", {}); } catch (error) { alertUser(error.message); }
});

const candidateList = byId("project-candidate");
let projectAssessment = null;
const draft = byId("project-example");
function updateCandidate() {
  if (!projectAssessment) return;
  draft.value = projectAssessment.candidates[Number(candidateList.value)]?.snippet || projectAssessment.snippet;
}
candidateList.addEventListener("change", updateCandidate);
byId("project-copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(draft.value);
    text("project-note", "Copied. Review the draft in a new cell or script.");
  } catch {
    draft.select();
    text("project-note", "Select and copy the draft from the text box.");
  }
});
const recipeKind = byId("recipe-kind");
function renderRecipeFields() {
  const kind = recipeKind.value;
  const causal = kind === "causal";
  visible("recipe-fields", kind !== "trainer");
  visible("recipe-supervised", !causal);
  visible("recipe-custom", kind === "custom");
  text("recipe-model-label", causal ? "Hugging Face model ID or local folder" : "Model variable");
  text("recipe-data-label", causal ? "Dataset file" : "Dataset variable");
  text("recipe-duration-label", causal ? "Updates" : "Epochs");
  byId("recipe-model").value = causal ? "hf-internal-testing/tiny-random-gpt2" : "model";
  byId("recipe-data").value = causal ? "training.jsonl" : "train_dataset";
}
recipeKind.addEventListener("change", renderRecipeFields);
byId("recipe-draft").addEventListener("click", () => {
  const kind = recipeKind.value;
  const read = id => byId("recipe-" + id).value.trim();
  let call = "gpu_pool.fit(trainer)";
  if (kind !== "trainer") {
    const numbers = ["batch", "duration", "checkpoint"].map(id => byId("recipe-" + id));
    if (numbers.some(input => !input.value || !input.checkValidity())) return alertUser("Enter valid batch, duration and checkpoint values.");
    const [batch, duration, checkpoint] = numbers.map(input => Number(input.value));
    if (!read("model") || !read("data")) return alertUser("Enter the model and dataset.");
    if (kind === "causal") {
      call = `gpu_pool.fit_causal(${JSON.stringify(read("data"))}, model=${JSON.stringify(read("model"))},
`
        + `                         batch=${batch}, steps=${duration}, checkpoint_interval=${checkpoint})`;
    } else {
      if (![read("model"), read("data")].every(value => /^[A-Za-z_][A-Za-z_0-9]*$/.test(value)))
        return alertUser("Enter Python variable names for the model and dataset.");
      const factory = kind === "custom" ? `, project_file=${JSON.stringify(read("factory"))}` : "";
      call = `gpu_pool.train(${read("model")}, ${read("data")}, loss_fn=${JSON.stringify(read("loss"))},
`
        + `                     optimizer=${JSON.stringify(read("optimizer"))}, batch_size=${batch}, epochs=${duration},
`
        + `                     checkpoint_interval=${checkpoint}${factory})`;
    }
  }
  draft.value = `import gpu_pool

job = ${call}
result = job.wait()
print(result["adapter_path"])
`;
});
byId("project-save").addEventListener("click", async () => {
  const mode = byId("project-mode").value;
  if (!mode) return alertUser("Choose a notebook training mode.");
  const previous = role;
  role = mode;
  const selected = settings();
  role = previous;
  try {
    state = await api("project-profile", {mode, settings: selected});
    text("project-note", "Saved. Run the reviewed integration draft from your notebook or script.");
  }
  catch (error) { alertUser(error.message); }
});
byId("project-scan").addEventListener("click", async () => {
  try {
    projectAssessment = await api("project-scan", {path: byId("project-path").value.trim()});
    const assessment = projectAssessment;
    candidateList.replaceChildren(...assessment.candidates.map((item, index) =>
      new Option(`${item.location}:${item.line} · ${item.excerpt}`, String(index))));
    if (!assessment.candidates.length) candidateList.add(new Option("Use the workflow draft", ""));
    const fields = {
      Workflow: assessment.workflow,
      Frameworks: assessment.frameworks.join(", ") || "Review project imports",
      Models: assessment.models.join(", ") || "Review model construction",
      Datasets: assessment.datasets.join(", ") || assessment.supported_datasets,
      "Runtime dependencies to review": [...assessment.dependencies_to_review, ...assessment.unsupported_frameworks].join(", "),
      "Notebook dependencies": assessment.notebook_dependencies.join(", "),
      Hardware: assessment.hardware,
      "Integration review": assessment.review,
      "Sharing feasibility": assessment.feasibility,
      ...(assessment.skipped_documents ? {"Source sections to review": assessment.skipped_documents} : {}),
    };
    const details = byId("project-assessment");
    details.replaceChildren(...Object.entries(fields).filter(([, value]) => value).map(([label, value]) => {
      const item = document.createElement("div");
      item.append(Object.assign(document.createElement("dt"), {textContent: label}),
                  Object.assign(document.createElement("dd"), {textContent: value}));
      return item;
    }));
    visible("project-assessment", true);
    text("project-note", "Review the suggested workflow and select a training call if one was found.");
    text("project-transfer", assessment.data_delivery);
    updateCandidate();
  } catch (error) { alertUser(error.message); }
});
