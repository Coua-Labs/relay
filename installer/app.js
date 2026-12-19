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

function isFullModel(st = state, rep = report) {
  const contract = st.workload_contract || rep?.workload_contract || rep?.training?.workload_contract;
  const workload = st.workload || rep?.training?.workload;
  const model = st.model || rep?.model || "";
  return contract === "torch-supervised-v1" || workload === "pytorch-supervised" || /^PyTorch\//i.test(model);
}

function artifactNoun(st = state, rep = report) {
  return isFullModel(st, rep) ? "model" : "adapter";
}

function artifactTitleNoun(st = state, rep = report) {
  return isFullModel(st, rep) ? "Model" : "Adapter";
}

function copyText(value, label) {
  if (!value) return;
  navigator.clipboard?.writeText(value).then(
    () => { alertUser(`Copied ${label}.`); alertTimer = setTimeout(() => alertUser(""), 2500); },
    () => { alertUser(`Select and copy ${label} from Diagnostics.`); }
  );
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

function copyNotice() {
  alertUser("Pairing link copied. Send it privately.");
  alertTimer = setTimeout(() => alertUser(""), 3500);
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
  const terminal = ["complete", "stopped", "error"].includes(state.stage);
  const duration = seconds => seconds >= 60 ? `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s` : `${Math.round(seconds)}s`;
  text("execution-title", planning ? "Select devices to start"
    : plan ? `Scheduler plan (${plan.selected.length} of ${execution.devices.length} reported)` : "Available devices");
  const estimate = !plan ? (execution.elastic ? "Start whenever you’re ready. Guests can join during training." : "Start whenever you’re ready.")
    : terminal ? (plan.selected.length > 1 ? `Ran on ${plan.selected.length} devices.` : "Ran on local GPU.")
    : plan.seconds == null ? "Estimated completion unavailable (insufficient compatible timing history)."
      : `Estimated completion ${duration(plan.seconds)} (range ${plan.range.map(duration).join("–")})${plan.saved_seconds > 0 && plan.alternatives?.some(o => o.workers.length === 1 && o.seconds != null) ? ` · est. ${duration(plan.saved_seconds)} faster than local (${(plan.improvement * 100).toFixed(0)}%)` : ""}`;
  text("execution-estimate", estimate);
  visible("membership-history", Boolean(execution.events?.length));
  byId("membership-events").replaceChildren(...(execution.events || []).map(event => {
    const item = document.createElement("li");
    item.textContent = `Update ${event.step + 1} · ${event.reason}`;
    return item;
  }));
  const label = r => r === "host" ? "This PC" : `Guest ${r.slice(5) || 1}`;
  // Only render pre-start manual device selector here; live/completed workers live in the single consolidated #workers view.
  visible("execution-devices", planning);
  if (planning) {
    byId("execution-devices").replaceChildren(...execution.devices.map(device => {
      const item = document.createElement("li");
      const caption = document.createElement("label");
      if (execution.mode === "manual" && device.role !== "host") {
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.disabled = !device.ready;
        if (!device.ready) manualDevices.delete(device.role);
        checkbox.checked = manualDevices.has(device.role);
        checkbox.addEventListener("change", () => checkbox.checked ? manualDevices.add(device.role) : manualDevices.delete(device.role));
        caption.append(checkbox);
      }
      const stateLabel = device.ready ? "Available" : "Waiting for GPU";
      caption.append([label(device.role), device.name, stateLabel,
        device.free_mib != null && device.total_mib != null && `${device.free_mib}/${device.total_mib} MiB free`,
        device.rtt != null && `${Math.round(device.rtt * 1000)} ms RTT`].filter(Boolean).join(" · "));
      item.append(caption);
      return item;
    }));
  } else {
    byId("execution-devices").replaceChildren();
  }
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
  const activeRep = state.run_id && report?.id === state.run_id ? report : null;
  const fullModel = isFullModel(state, activeRep);
  const modelName = activeRep?.model || state.model || "Qwen/Qwen2.5-0.5B";
  text("job-title", modelName);
  const policy = {solo: "1 worker · Prefetch on", equal: fixed(state.batch), adaptive: "Automatic split", fixed: "Fixed allocation"}[state.policy];
  const trainingKind = fullModel ? "Full model" : "LoRA adapter";
  text("job-subline", [titles[jobRole], trainingKind, state.batch && `Batch ${state.batch}`, policy,
    deliveryLabel(state.delivery), jobRole !== "solo" && state.delivery && (state.prefetch ? "Prefetch one batch" : "Prefetch off")]
    .filter(Boolean).join("  ·  "));
  byId("stage").dataset.kind = state.stage || "";
  const stageLabel = state.stage === "exporting" ? `Exporting ${artifactNoun(state, activeRep)}` : (stages[state.stage] || "Opening job");
  text("stage", stageLabel);
  text("commit-label", "Committed updates");
  text("commits", state.step || 0);
  text("maximum", state.maximum ? `/ ${state.maximum}` : "");
  byId("progress").max = state.maximum || 1;
  byId("progress").value = state.step || 0;

  // Hide stale ETA on completed jobs; show ETA only while running
  const showEta = !terminal && state.busy && state.execution?.estimated_remaining_seconds != null;
  text("eta-label", showEta ? `Est. remaining ${formatDuration(state.execution.estimated_remaining_seconds)}` : "");

  // Prominent completed-job action bar
  const completed = state.stage === "complete";
  visible("completed-actions", completed);
  if (completed) {
    text("completed-heading", `${artifactTitleNoun(state, activeRep)} export complete`);
    text("open-artifact-primary", `Open ${artifactNoun(state, activeRep)}`);
    visible("open-artifact-primary", Boolean(state.adapter_path || state.checkpoint));
    visible("export-json-primary", Boolean(state.run_id));
    visible("export-csv-primary", Boolean(state.run_id));
    visible("compare-runs-primary", (state.history || []).length >= 2);
  }

  // Consolidated single worker view (combining execution.devices + clients + contributions)
  const clients = state.clients || {};
  const execution = state.execution;
  const plan = execution?.plan;
  const split = execution?.allocation?.split || plan?.split || state.last_allocation || {};
  const assignedTotal = Object.values(split).reduce((sum, n) => sum + (Number(n) || 0), 0);
  const execDevices = Object.fromEntries((execution?.devices || []).map(d => [d.role, d]));
  const identities = (plan?.selected || Object.keys(clients)).map(r => clients[r]?.gpu_uuid).filter(Boolean);
  const sameGpu = identities.length > new Set(identities).size;
  text("topology", sameGpu ? "Workers sharing a physical GPU" : jobRole === "solo" ? "Local GPU" : "");

  const roleSet = new Set();
  if (jobRole === "solo") roleSet.add("host");
  else if (jobRole === "guest") roleSet.add(state.lending_role || "guest");
  else {
    (execution?.devices || []).forEach(d => roleSet.add(d.role));
    (plan?.selected || []).forEach(r => roleSet.add(r));
    Object.keys(clients).forEach(r => roleSet.add(r));
    Object.keys(execution?.contributions || {}).forEach(r => roleSet.add(r));
    if (!roleSet.size) { roleSet.add("host"); roleSet.add("guest"); }
  }
  const roles = [...roleSet].sort((a, b) => (a === "host" ? -1 : b === "host" ? 1 : a.localeCompare(b)));
  const names = {host: jobRole === "solo" ? "Local worker" : "This PC (Host)", guest: jobRole === "guest" ? "Your GPU" : "Guest 1"};
  const roleLabel = r => names[r] || (r.startsWith("guest") ? `Guest ${r.slice(5) || 1}` : r);
  const pending = state.pending || [];
  const connected = client => Boolean(client?.observed_unix && Date.now() / 1000 - client.observed_unix < 12 &&
                                      !["left", "error", "complete"].includes(client.phase));
  const recent = activeRep?.updates?.at(-1);
  const unit = recent?.work_unit || plan?.admission?.work_unit || (fullModel ? "examples" : "targets");
  const canManage = execution?.elastic && plan && state.busy && !terminal;
  const lifecycleLabels = {disconnected: "Disconnected", unavailable: "GPU unavailable", paused: "Paused by owner",
    stalled: "Stalled", stopped: "Stopped by owner", revoked: "Revoked", profiling: "Preparing GPU", waiting: "Waiting for GPU"};

  byId("workers").replaceChildren(...roles.map(workerRole => {
    const client = clients[workerRole];
    const dev = execDevices[workerRole];
    const allocation = state.last_allocation?.[workerRole] ?? split[workerRole];
    const countDone = jobRole === "guest" ? state.guest_participation?.committed_receipts
      : (execution?.contributions?.[workerRole] ?? (activeRep ? activeRep.updates.filter(u => u.workers?.[workerRole]).length : null));
    const perf = recent?.workers?.[workerRole];
    const row = document.createElement("div");
    row.className = "worker-row";

    const head = document.createElement("div");
    head.className = "worker-head";
    const title = document.createElement("strong");
    title.textContent = roleLabel(workerRole);
    const badge = document.createElement("span");
    badge.className = "worker-badge";
    let statusText, badgeState = "active";
    if (dev?.lifecycle && lifecycleLabels[dev.lifecycle]) {
      statusText = lifecycleLabels[dev.lifecycle];
      badgeState = ["disconnected", "unavailable", "stalled", "revoked"].includes(dev.lifecycle) ? "error" : "inactive";
    } else if (state.stage === "standby") {
      statusText = "On standby"; badgeState = "standby";
    } else if (completed) {
      statusText = countDone ? "Contributed" : "Standby";
      badgeState = countDone ? "active" : "standby";
    } else if (terminal) {
      statusText = "Stopped"; badgeState = "inactive";
    } else if (pending.includes(workerRole)) {
      statusText = "Receipt received";
    } else if (connected(client)) {
      statusText = {preflight: "Waiting for GPU", verifying: "Checking CUDA", Ready: "GPU ready", running: "Training"}[client.phase] || "Active";
    } else if (plan && !split[workerRole]) {
      statusText = "Standby"; badgeState = "standby";
    } else if (client?.phase === "left") {
      statusText = "Disconnected"; badgeState = "error";
    } else {
      statusText = dev?.ready ? "Ready" : "Waiting"; badgeState = "inactive";
    }
    badge.textContent = statusText;
    badge.dataset.state = badgeState;
    head.append(title, badge);

    const allocEl = document.createElement("span");
    allocEl.className = "allocation";
    const pct = allocation != null && assignedTotal > 0 ? ` (${Math.round(allocation * 100 / assignedTotal)}%)` : "";
    allocEl.textContent = allocation === undefined ? "0 examples" : `${allocation} examples${pct}`;

    const gpuName = client?.gpu_name || dev?.name || (workerRole === (jobRole === "guest" ? state.lending_role || "guest" : "host") && state.gpu?.name);
    const free = client?.free_vram_mib ?? dev?.free_mib;
    const total = client?.total_vram_mib ?? dev?.total_mib;
    const computeRate = perf?.work_units_per_compute_second ?? perf?.targets_per_compute_second;
    const hardware = document.createElement("span");
    hardware.className = "worker-gpu";
    hardware.textContent = gpuName || "GPU pending";
    const meta = document.createElement("div");
    meta.className = "worker-meta";
    meta.textContent = [
      countDone != null && `${countDone} committed update${countDone === 1 ? "" : "s"}`,
      computeRate != null && `${fmt(computeRate)} ${unit}/s compute-only`,
      free != null && total != null && `${free}/${total} MiB VRAM free`,
      dev?.rtt != null && `${Math.round(dev.rtt * 1000)} ms RTT`
    ].filter(Boolean).join(" · ");

    row.append(head, hardware, allocEl, meta);

    if (canManage && workerRole !== "host" && dev && !["revoked", "stopped"].includes(dev.lifecycle)) {
      const controls = document.createElement("div");
      controls.className = "worker-controls";
      const addAction = (labelText, payload) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "quiet diag-copy";
        btn.textContent = labelText;
        btn.addEventListener("click", async () => {
          if (payload.action === "revoke" && !window.confirm("Revoke this device’s access to the job?")) return;
          try { state = await api("execution-control", {...payload, role: workerRole}); render(); }
          catch (error) { alertUser(error.message); }
        });
        controls.append(btn);
      };
      if (execution.mode === "manual") addAction(split[workerRole] ? "Remove from training" : "Allow to train", {action: "allow", allowed: !split[workerRole]});
      addAction("Revoke access", {action: "revoke"});
      row.append(controls);
    }
    return row;
  }));

  // Compact allocation history (show only initial + changes + last if long, or full short list)
  const history = state.allocation_history || [];
  const decision = state.scheduler_decision || history.at(-1);
  const historyShown = ["shared", "auto"].includes(jobRole) && (decision || history.length);
  visible("history", Boolean(historyShown));
  if (historyShown) {
    text("decision", {warming: "Warming up on committed updates", kept: "Kept the previous split",
      changed: "Adjusted the split using measured work", fixed: "Fixed equal split"}[decision?.decision] || decision?.reason || "");
    const compact = history.filter((entry, idx) => idx === 0 || idx === history.length - 1 ||
      JSON.stringify(entry.split) !== JSON.stringify(history[idx - 1].split));
    byId("history-list").replaceChildren(...compact.map(entry => {
      const item = document.createElement("li");
      const amounts = Object.entries(entry.split).map(([device, examples]) => `${roleLabel(device)} ${examples}`);
      item.textContent = [`Step ${entry.step}`, ...amounts].join(" · ");
      return item;
    }));
  }

  // Diagnostics & paths (expandable, with copy actions)
  const diagEntries = [
    (state.run_id || state.coordinator_job || state.job) && ["Job ID", state.run_id || state.coordinator_job || state.job, true],
    state.dataset_fingerprint && ["Dataset fingerprint", state.dataset_fingerprint, true],
    state.adapter_path && [`Exported ${artifactNoun(state, activeRep)} path`, state.adapter_path, true],
    state.checkpoint && ["Checkpoint SQLite path", state.checkpoint, true],
    plan?.admission?.gradient_wire_bytes != null && ["Gradient upload per worker", bytes(plan.admission.gradient_wire_bytes), false],
    recent?.communication_seconds != null && ["Last update transfer time", `${fmt(recent.communication_seconds, 3)} s`, false],
    state.execution_elapsed != null && ["Coordinator step window", formatDuration(state.execution_elapsed), false],
  ].filter(Boolean);
  byId("diagnostics-list").replaceChildren(...diagEntries.map(([k, v, copyable]) => {
    const wrap = document.createElement("div");
    wrap.className = "diag-item";
    wrap.append(
      Object.assign(document.createElement("dt"), {textContent: k}),
      Object.assign(document.createElement("dd"), {textContent: String(v)})
    );
    if (copyable) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiet diag-copy";
      btn.textContent = "Copy";
      btn.setAttribute("aria-label", `Copy ${k}`);
      btn.addEventListener("click", () => copyText(String(v), k));
      wrap.append(btn);
    }
    return wrap;
  }));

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
  if (fullModel && /adapter export complete/i.test(message)) {
    message = message.replace(/adapter export complete/i, "model export complete");
  }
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
  visible("open-checkpoint", Boolean(state.checkpoint));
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

function chart(id, series, unit = "", options = {}) {
  const canvas = byId(id);
  const ctx = canvas.getContext("2d");
  const colors = ["#175ecc", "#b45a12", "#9c4a24", "#7e4b96", "#4d681d", "#9c3257", "#42696d", "#684f3e"];
  const entries = Object.entries(series).filter(([, values]) => values.some(Number.isFinite));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "12px system-ui, Segoe UI, sans-serif";
  ctx.fillStyle = "#536774";
  if (!entries.length) {
    ctx.fillText("No measurements available yet", 12, 34);
    canvas.setAttribute("aria-label", "No measurements available");
    return;
  }
  const all = entries.flatMap(([, values]) => values.filter(Number.isFinite));
  const low = Math.min(...all);
  const high = Math.max(...all);
  const maxLen = Math.max(...entries.map(([, values]) => values.length));
  const hasMissing = entries.some(([name, values]) => !/held-out|validation/i.test(name) && values.some(v => !Number.isFinite(v)));
  const last = entries.map(([label, values]) => {
    const valid = values.filter(Number.isFinite);
    return `${label} ${fmt(valid.at(-1), 2)}${unit}`;
  });
  canvas.setAttribute("aria-label", last.join(", "));
  const left = 64, right = canvas.width - 16, top = 16, bottom = canvas.height - 46;
  const mid = (top + bottom) / 2;
  if (options.selected != null && maxLen > 1) {
    const x = left + options.selected * (right - left) / (maxLen - 1);
    ctx.fillStyle = "#dae9ff";
    ctx.fillRect(x - 4, top, 8, bottom - top);
  }

  // Grid & frame
  ctx.strokeStyle = "#e6efef";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, mid);
  ctx.lineTo(right, mid);
  ctx.stroke();
  ctx.strokeStyle = "#cddce0";
  ctx.strokeRect(left, top, right - left, bottom - top);

  // Y-axis labels (right-aligned so long units never overlap the plot frame)
  ctx.fillStyle = "#465b67";
  const digits = high - low < 1 ? 3 : 1;
  const tickUnit = unit.trim().length <= 4 ? unit : "";
  ctx.textAlign = "right";
  ctx.fillText(fmt(high, digits) + tickUnit, left - 6, top + 8);
  ctx.fillText(fmt(low, digits) + tickUnit, left - 6, bottom + 2);
  ctx.textAlign = "left";

  // X-axis step labels
  const xLabel = options.xLabel || "Step";
  ctx.fillText(`${xLabel} 1`, left, bottom + 14);
  if (maxLen > 1) {
    const endText = `${xLabel} ${maxLen}`;
    ctx.fillText(endText, Math.max(left + 56, right - ctx.measureText(endText).width), bottom + 14);
  }
  if (hasMissing) {
    const gapText = "gaps = missing samples";
    ctx.fillStyle = "#6c7f8a";
    ctx.fillText(gapText, left + (right - left - ctx.measureText(gapText).width) / 2, bottom + 14);
  }

  entries.forEach(([name, values], index) => {
    const color = colors[index % colors.length];
    const isEval = /held-out|validation/i.test(name);
    ctx.fillStyle = ctx.strokeStyle = color;
    ctx.lineWidth = isEval ? 1.5 : 2;
    let previous = null;
    values.forEach((value, offset) => {
      if (!Number.isFinite(value)) { previous = null; return; }
      const x = maxLen <= 1 ? left + 12 : left + offset * (right - left) / (maxLen - 1);
      const y = high === low ? mid : bottom - (value - low) * (bottom - top) / (high - low);
      if (previous && !isEval) {
        ctx.beginPath();
        ctx.moveTo(...previous);
        ctx.lineTo(x, y);
        ctx.stroke();
      }
      if (isEval) {
        ctx.beginPath();
        ctx.moveTo(x, y - 4);
        ctx.lineTo(x + 4, y);
        ctx.lineTo(x, y + 4);
        ctx.lineTo(x - 4, y);
        ctx.closePath();
        ctx.fill();
      } else {
        ctx.fillRect(x - 2, y - 2, 4, 4);
      }
      previous = [x, y];
    });
    const lx = left + (index % 4) * 106;
    const ly = bottom + 31 + Math.floor(index / 4) * 14;
    ctx.fillRect(lx, ly - 8, 8, 8);
    ctx.fillStyle = "#223845";
    ctx.fillText(name, lx + 12, ly);
  });
}

const formatRate = rate => fmt(rate, rate < 10 ? 2 : 0);
function updateRate(point) {
  return point?.work_unit ? point.work_units_per_second : point?.targets_per_second;
}

// Follow new commits until the user pins an earlier update.
let inspectedRun;
let pinnedStep;
function inspectUpdates(points, unit, validation) {
  const picker = byId("step-picker");
  if (inspectedRun !== state.run_id) {
    inspectedRun = state.run_id;
    pinnedStep = null;
  }
  picker.max = points.length;
  function show(index) {
    const point = points[index];
    const rate = updateRate(point);
    picker.value = index + 1;
    const options = {selected: pinnedStep == null ? null : index};
    chart("loss-chart", {Training: points.map(p => p.training_loss), "Held-out eval": validation}, "", options);
    chart("throughput-chart", {[`${unit}/s`]: points.map(updateRate)}, ` ${unit}/s`, options);
    byId("step-latest").disabled = pinnedStep == null;
    text("step-reading", [
      `#${point.update ?? index + 1}`,
      `Loss ${Number.isFinite(point.training_loss) ? fmt(point.training_loss, 4) : "—"}`,
      Number.isFinite(validation[index]) && `Eval ${fmt(validation[index], 4)}`,
      Number.isFinite(rate) ? `${formatRate(rate)} ${unit}/s` : "Rate unavailable",
      Number.isFinite(point.seconds) && `${fmt(point.seconds, 2)} s`
    ].filter(Boolean).join("   ·   "));
  }
  picker.oninput = () => { pinnedStep = picker.valueAsNumber - 1; show(pinnedStep); };
  byId("step-latest").onclick = () => { pinnedStep = null; show(points.length - 1); };
  show(Math.min(pinnedStep ?? points.length - 1, points.length - 1));
}

function renderMetrics() {
  const active = state.run_id && report?.id === state.run_id ? report : null;
  const terminal = ["complete", "stopped", "error"].includes(state.stage);
  const completed = state.stage === "complete";
  visible("training-metrics", Boolean(state.run_id));
  if (state.run_id && sampleRun !== state.run_id) {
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
    ? Object.values(state.clients || {}).filter(client => ["running", "training"].includes(client.phase)).length : 0);
  const contributedRoles = new Set([
    ...Object.entries(state.execution?.contributions || {}).filter(([, c]) => c > 0).map(([r]) => r),
    ...points.flatMap(p => Object.keys(p.workers || {}))
  ]);
  const contributed = contributedRoles.size;

  // Populate top KPI strip
  const elapsedSec = active?.elapsed_seconds ?? (active?.started_at ? (active.finished_at || Date.now() / 1000) - active.started_at : state.execution_elapsed);
  text("kpi-elapsed", elapsedSec != null ? formatDuration(elapsedSec) : "—");
  text("kpi-elapsed-note", active?.started_at ? (active.finished_at ? "Start to finish" : "Since start") : state.execution_elapsed != null ? "Coordinator window" : "Waiting to start");
  const unit = last?.work_unit || state.execution?.plan?.admission?.work_unit || (isFullModel(state, active) ? "examples" : "targets");
  const rate = updateRate(last);
  text("kpi-throughput", Number.isFinite(rate) ? `${formatRate(rate)} ${unit}/s` : "—");
  if (active?.held_out_metrics?.accuracy != null) {
    text("kpi-quality-label", "Held-out accuracy");
    text("kpi-quality", `${fmt(active.held_out_metrics.accuracy * 100)}%`);
    text("kpi-quality-note", active.held_out_loss != null ? `Held-out loss ${fmt(active.held_out_loss, 4)}` : "Held-out evaluation");
  } else if (active?.held_out_metrics?.rmse != null) {
    text("kpi-quality-label", "Held-out RMSE");
    text("kpi-quality", fmt(active.held_out_metrics.rmse, 4));
    text("kpi-quality-note", active.held_out_metrics.mae != null ? `MAE ${fmt(active.held_out_metrics.mae, 4)}` : "Held-out evaluation");
  } else if (active?.held_out_loss != null) {
    text("kpi-quality-label", "Held-out loss");
    text("kpi-quality", fmt(active.held_out_loss, 4));
    text("kpi-quality-note", active.perplexity != null ? `Perplexity ${fmt(active.perplexity, 2)}` : "Held-out evaluation");
  } else if (last?.training_loss != null) {
    text("kpi-quality-label", "Training loss");
    text("kpi-quality", fmt(last.training_loss, 4));
    text("kpi-quality-note", `Update ${state.step || points.length}`);
  } else {
    text("kpi-quality-label", "Quality metric");
    text("kpi-quality", "—");
    text("kpi-quality-note", "After first commit");
  }
  text("kpi-gpus", completed ? `${contributed} used` : `${running} active`);
  text("kpi-gpus-note", completed ? "Run complete" : `${contributed} contributed`);

  visible("primary-charts", Boolean(last));
  if (!state.run_id) return;
  text("metrics-run", state.run_id);
  const fields = {
    Model: active?.model || state.model || "Qwen/Qwen2.5-0.5B",
    "Artifact type": isFullModel(state, active) ? "Full model" : "LoRA adapter",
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
    ...(!terminal && remaining > 0 ? {"Remaining updates": remaining} : {}),
    "End-to-end elapsed": elapsedSec != null ? formatDuration(elapsedSec) : null,
    ...(!terminal && remaining > 0 && state.execution?.estimated_remaining_seconds != null
      ? {"Estimated remaining": formatDuration(state.execution.estimated_remaining_seconds)} : {}),
    "Active GPUs now": running,
    "Contributed GPUs": contributed,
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
    ...(Number.isFinite(rate) ? {"Last update rate": `${formatRate(rate)} ${unit}/s`} : {}),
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
  if (!validation.some(Number.isFinite) && Number.isFinite(active?.held_out_loss) && points.length) {
    validation[points.length - 1] = active.held_out_loss;
  }
  text("work-caption", `Throughput (${unit}/s)`);
  text("worker-caption", `Per-device compute rate (${unit}/s, compute-only)`);
  inspectUpdates(points, unit, validation);
  const label = role => role === "host" ? "This PC" : "Guest " + (role.slice(5) || "1");
  const roles = [...new Set(points.flatMap(point => Object.keys(point.workers)))].sort();
  const series = field => Object.fromEntries(roles.map(role =>
    [label(role), points.map(point => point.workers[role]?.[field])]));
  chart("worker-chart", series(last.work_unit ? "work_units_per_compute_second" : "targets_per_compute_second"), ` ${unit}/s`);
  chart("allocation-chart", series("examples"), " ex");
  chart("transfer-chart", series("transfer_seconds"), "s");
  const devices = [...new Set(deviceSamples.flatMap(sample => sample.hardware.map(device => device.role)))].sort();
  const readings = convert => Object.fromEntries(devices.map(role =>
    [label(role), deviceSamples.map(sample => convert(sample.hardware.find(device => device.role === role)))]));
  chart("utilization-chart", readings(device => device?.utilization), "%", {xLabel: "Sample"});
  chart("memory-chart", readings(device => device?.total_mib != null && device?.free_mib != null
    ? (device.total_mib - device.free_mib) / 1024 : null), " GiB", {xLabel: "Sample"});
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
byId("open-artifact-primary").addEventListener("click", async () => {
  try {
    if (state.run_id && state.adapter_path) await api("report-artifact", {id: state.run_id});
    else await api("checkpoint", {});
  } catch (error) { alertUser(error.message); }
});
byId("export-json-primary").addEventListener("click", () => {
  if (state.run_id) { byId("report-job").value = state.run_id; downloadReport("json"); }
});
byId("export-csv-primary").addEventListener("click", () => {
  if (state.run_id) { byId("report-job").value = state.run_id; downloadReport("csv"); }
});
byId("compare-runs-primary").addEventListener("click", () => {
  const panel = byId("job-reports");
  panel.open = true;
  if (state.run_id) byId("report-job").value = state.run_id;
  panel.scrollIntoView({behavior: "smooth", block: "start"});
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
