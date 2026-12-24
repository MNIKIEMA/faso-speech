from __future__ import annotations

import csv
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_file

from faso_speech.io import write_and_rename
from faso_speech.models import RecordStatus

STATUS_OPTIONS = [
    RecordStatus.ACCEPTED.value,
    RecordStatus.REJECTED.value,
    RecordStatus.NEEDS_REVIEW.value,
    RecordStatus.TIMING_MISMATCH.value,
    RecordStatus.CANDIDATE.value,
]
VALID_STATUSES = set(STATUS_OPTIONS)

PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Faso Speech Review</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --border: #dde3ec;
    --text: #111827;
    --muted: #64748b;
    --accent: #1d4ed8;
    --green: #15803d;
    --green-bg: #dcfce7;
    --red: #b91c1c;
    --red-bg: #fee2e2;
    --amber: #b45309;
    --amber-bg: #fef3c7;
    --purple: #6d28d9;
    --purple-bg: #ede9fe;
    --slate: #475569;
    --slate-bg: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", sans-serif;
    line-height: 1.45;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 12px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
  .brand .path { font-size: 12px; color: var(--muted); word-break: break-all; }
  .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .segmented {
    display: inline-flex;
    background: #eef2f7;
    border-radius: 8px;
    padding: 3px;
    border: 1px solid var(--border);
  }
  .segmented button {
    border: none;
    background: transparent;
    color: var(--slate);
    padding: 6px 14px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
  }
  .segmented button.active {
    background: var(--surface);
    color: var(--text);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.1);
  }
  .filters {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    padding: 10px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .filters select, .filters input[type="search"] {
    height: 34px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 0 10px;
    font: inherit;
    font-size: 13px;
    background: #fff;
    color: var(--text);
  }
  .filters input[type="search"] { flex: 1 1 220px; min-width: 180px; }
  .toggle-label {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: var(--slate);
    cursor: pointer;
    user-select: none;
    padding: 0 4px;
  }
  .stats-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 8px 20px;
    font-size: 12px;
    color: var(--muted);
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .pill.clickable { cursor: pointer; }
  .pill.clickable:hover { border-color: #94a3b8; }
  .pill.active-filter { outline: 2px solid var(--accent); outline-offset: 1px; }
  .st-accepted { background: var(--green-bg); color: var(--green); border-color: #bbf7d0; }
  .st-rejected { background: var(--red-bg); color: var(--red); border-color: #fecaca; }
  .st-needs_review { background: var(--amber-bg); color: var(--amber); border-color: #fde68a; }
  .st-timing_mismatch { background: var(--purple-bg); color: var(--purple); border-color: #ddd6fe; }
  .st-candidate { background: var(--slate-bg); color: var(--slate); border-color: #cbd5e1; }

  .container { max-width: 920px; margin: 14px auto 32px; padding: 0 16px; }
  .container.wide { max-width: 1280px; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    overflow: hidden;
  }
  .card-nav {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 18px;
    background: #f8fafc;
    border-bottom: 1px solid var(--border);
  }
  .nav-controls { display: flex; align-items: center; gap: 8px; }
  .btn {
    border: 1px solid #cbd5e1;
    background: var(--surface);
    color: var(--text);
    border-radius: 7px;
    padding: 6px 12px;
    font: inherit;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .btn:hover:not(:disabled) { background: #f1f5f9; border-color: #94a3b8; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .jump-wrap { display: inline-flex; align-items: center; gap: 5px; font-size: 13px; color: var(--slate); }
  .jump-input {
    width: 68px;
    height: 30px;
    text-align: center;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    font: inherit;
    font-size: 13px;
    font-weight: 600;
  }
  .card-body { padding: 20px; display: grid; gap: 16px; }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .chunk-id {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: var(--text);
    background: #f1f5f9;
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  .audio-box {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    display: grid;
    gap: 8px;
  }
  .audio-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .audio-row audio { flex: 1 1 320px; height: 40px; }
  .speed-group { display: inline-flex; gap: 4px; }
  .speed-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--slate);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .speed-btn.active { background: #1e293b; color: #fff; border-color: #1e293b; }
  .audio-missing {
    color: var(--red);
    background: var(--red-bg);
    border: 1px solid #fecaca;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
  }
  .transcript {
    background: #ffffff;
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 16px 18px;
    font-size: 21px;
    line-height: 1.55;
    white-space: pre-wrap;
    color: var(--text);
  }
  .note-row { display: grid; gap: 6px; }
  .note-header { display: flex; justify-content: space-between; align-items: center; }
  .note-header label { font-size: 12px; font-weight: 700; color: var(--slate); }
  textarea {
    width: 100%;
    min-height: 58px;
    resize: vertical;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 9px 11px;
    font: inherit;
    font-size: 14px;
  }
  .actions {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
  }
  .action-btn {
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 11px 10px;
    font: inherit;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 3px;
    transition: transform 0.05s ease, box-shadow 0.1s ease;
  }
  .action-btn:active { transform: translateY(1px); }
  .action-btn.current { box-shadow: 0 0 0 2px #0f172a; }
  .action-btn kbd {
    font-family: ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
    opacity: 0.8;
    background: rgba(255, 255, 255, 0.55);
    padding: 1px 6px;
    border-radius: 4px;
  }
  .act-accepted { background: var(--green-bg); color: var(--green); border-color: #86efac; }
  .act-accepted:hover { background: #bbf7d0; }
  .act-rejected { background: var(--red-bg); color: var(--red); border-color: #fca5a5; }
  .act-rejected:hover { background: #fecaca; }
  .act-needs_review { background: var(--amber-bg); color: var(--amber); border-color: #fcd34d; }
  .act-needs_review:hover { background: #fde68a; }
  .act-timing_mismatch { background: var(--purple-bg); color: var(--purple); border-color: #c4b5fd; }
  .act-timing_mismatch:hover { background: #ddd6fe; }
  .act-candidate { background: var(--slate-bg); color: var(--slate); border-color: #cbd5e1; }
  .act-candidate:hover { background: #cbd5e1; }

  .footer-hint {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 10px 18px;
    background: #f8fafc;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
  }
  .toast { font-weight: 600; color: var(--green); min-height: 18px; }
  .toast.error { color: var(--red); }

  .empty-state {
    padding: 48px 24px;
    text-align: center;
    color: var(--muted);
  }
  .empty-state h2 { margin: 0 0 8px; color: var(--text); font-size: 18px; }

  /* List mode */
  .list-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    text-align: left;
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th { background: #f8fafc; font-weight: 700; color: var(--slate); position: sticky; top: 0; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #f8fafc; }
  tbody tr.active-row { background: #eff6ff; }
  td.col-num { color: var(--muted); width: 48px; text-align: right; }
  td.col-id { font-family: ui-monospace, monospace; font-size: 12px; white-space: nowrap; }
  td.col-text { min-width: 300px; max-width: 540px; white-space: pre-wrap; }
  td.col-dur { white-space: nowrap; color: var(--muted); }
  .pager {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 14px;
    background: #f8fafc;
    border-top: 1px solid var(--border);
    font-size: 13px;
    color: var(--slate);
  }
  .hidden { display: none !important; }
  @media (max-width: 720px) {
    .actions { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .transcript { font-size: 18px; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <h1>Faso Speech Review</h1>
      <div class="path" id="meta-path"></div>
    </div>
    <div class="topbar-right">
      <div class="segmented" role="tablist" aria-label="View mode">
        <button id="mode-review" class="active" type="button">Review [L]</button>
        <button id="mode-list" type="button">List [L]</button>
      </div>
    </div>
  </header>

  <section class="filters">
    <select id="filter-language"><option value="">All languages</option></select>
    <select id="filter-content"><option value="">All content</option></select>
    <select id="filter-status"><option value="">All statuses</option></select>
    <input id="filter-search" type="search" placeholder="Search text, chunk_id, record_id, note... [/]">
    <label class="toggle-label"><input type="checkbox" id="opt-autoplay" checked> Autoplay</label>
    <label class="toggle-label"><input type="checkbox" id="opt-autoadvance" checked> Auto-advance</label>
  </section>

  <section class="stats-bar" id="stats-bar"></section>

  <main class="container" id="main-container">
    <!-- Review Mode -->
    <div id="review-view" class="card">
      <div class="card-nav">
        <div class="nav-controls">
          <button class="btn" id="btn-prev" type="button">← Prev</button>
          <span class="jump-wrap">
            Item
            <input class="jump-input" id="jump-index" type="number" min="1" value="1">
            / <span id="total-filtered">0</span>
          </span>
          <button class="btn" id="btn-next" type="button">Next →</button>
        </div>
        <div class="nav-controls">
          <button class="btn" id="btn-undo" type="button" disabled>Undo [Z]</button>
        </div>
      </div>

      <div id="review-content" class="card-body">
        <div class="meta-row">
          <span class="chunk-id" id="r-chunk-id"></span>
          <span class="pill" id="r-status-pill"></span>
          <span id="r-meta-info"></span>
        </div>

        <div class="audio-box">
          <div id="r-audio-missing" class="audio-missing hidden"></div>
          <div class="audio-row">
            <audio id="r-audio" controls preload="auto"></audio>
            <button class="btn" id="btn-replay" type="button">Replay [Space]</button>
            <div class="speed-group" aria-label="Playback speed">
              <button class="speed-btn" data-rate="0.75" type="button">0.75×</button>
              <button class="speed-btn active" data-rate="1" type="button">1×</button>
              <button class="speed-btn" data-rate="1.25" type="button">1.25×</button>
              <button class="speed-btn" data-rate="1.5" type="button">1.5×</button>
            </div>
          </div>
        </div>

        <div class="transcript" id="r-text"></div>

        <div class="note-row">
          <div class="note-header">
            <label for="r-note">Review note (saved automatically with any status click)</label>
            <button class="btn" id="btn-save-note" type="button">Save note [Ctrl+Enter]</button>
          </div>
          <textarea id="r-note" placeholder="Optional note (e.g. cut speech, background noise, wrong text)..."></textarea>
        </div>

        <div class="actions" id="action-buttons">
          <button class="action-btn act-accepted" data-status="accepted" type="button">
            <span>Accept</span><kbd>A / 1</kbd>
          </button>
          <button class="action-btn act-rejected" data-status="rejected" type="button">
            <span>Reject</span><kbd>R / 2</kbd>
          </button>
          <button class="action-btn act-needs_review" data-status="needs_review" type="button">
            <span>Needs review</span><kbd>N / 3</kbd>
          </button>
          <button class="action-btn act-timing_mismatch" data-status="timing_mismatch" type="button">
            <span>Timing mismatch</span><kbd>T / 4</kbd>
          </button>
          <button class="action-btn act-candidate" data-status="candidate" type="button">
            <span>Candidate</span><kbd>C / 5</kbd>
          </button>
        </div>
      </div>

      <div id="review-empty" class="empty-state hidden">
        <h2>No matching clips</h2>
        <p>Adjust or clear the filters above to review more items.</p>
      </div>

      <div class="footer-hint">
        <div>Keys: <strong>Space</strong> play/pause · <strong>←/→</strong> prev/next · <strong>A/R/N/T/C</strong> label &amp; save · <strong>Z</strong> undo · <strong>L</strong> toggle list</div>
        <div class="toast" id="toast"></div>
      </div>
    </div>

    <!-- List Mode -->
    <div id="list-view" class="card hidden">
      <div class="list-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>chunk_id</th>
              <th>text</th>
              <th>dur</th>
              <th>lang</th>
              <th>status</th>
              <th>review_note</th>
            </tr>
          </thead>
          <tbody id="list-tbody"></tbody>
        </table>
      </div>
      <div class="pager">
        <span id="list-pager-info"></span>
        <div class="nav-controls">
          <button class="btn" id="list-prev" type="button">← Prev page</button>
          <button class="btn" id="list-next" type="button">Next page →</button>
        </div>
      </div>
    </div>
  </main>

<script>
const PAGE_SIZE = 50;
const STATUS_ORDER = ["accepted", "rejected", "needs_review", "timing_mismatch", "candidate"];

let allRows = [];
let filteredRows = [];
let currentIndex = 0;
let currentMode = "review";
let listPage = 0;
let playbackRate = 1;
let undoStack = [];
let searchTimer = null;

const el = (id) => document.getElementById(id);

function loadBoolPref(key, fallback) {
  const raw = localStorage.getItem(key);
  return raw === null ? fallback : raw === "1";
}

function showToast(msg, isError = false) {
  const node = el("toast");
  node.textContent = msg;
  node.className = isError ? "toast error" : "toast";
}

function populateSelect(selectEl, values, defaultLabel) {
  const current = selectEl.value;
  selectEl.innerHTML = "";
  const opt0 = document.createElement("option");
  opt0.value = "";
  opt0.textContent = defaultLabel;
  selectEl.appendChild(opt0);
  for (const val of values) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = val;
    selectEl.appendChild(opt);
  }
  selectEl.value = values.includes(current) ? current : "";
}

function applyFilters(preserveChunkId = null) {
  const lang = el("filter-language").value;
  const content = el("filter-content").value;
  const status = el("filter-status").value;
  const query = el("filter-search").value.trim().toLowerCase();

  filteredRows = allRows.filter((row) => {
    if (lang && row.language !== lang) return false;
    if (content && row.content_type !== content) return false;
    if (status && row.status !== status) return false;
    if (query) {
      const hay = [
        row.chunk_id,
        row.record_id,
        row.catalog_id,
        row.text,
        row.review_note,
      ].join(" ").toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  if (preserveChunkId) {
    const idx = filteredRows.findIndex((r) => r.chunk_id === preserveChunkId);
    if (idx >= 0) {
      currentIndex = idx;
    } else if (currentIndex >= filteredRows.length) {
      currentIndex = Math.max(0, filteredRows.length - 1);
    }
  } else {
    currentIndex = Math.min(currentIndex, Math.max(0, filteredRows.length - 1));
  }

  listPage = Math.floor(currentIndex / PAGE_SIZE);
  renderStats();
  renderCurrentView(false);
}

function renderStats() {
  const bar = el("stats-bar");
  bar.innerHTML = "";
  const totalSec = filteredRows.reduce((acc, r) => acc + (parseFloat(r.duration) || 0), 0);
  const counts = {};
  for (const r of allRows) {
    counts[r.status] = (counts[r.status] || 0) + 1;
  }

  const summaryPill = document.createElement("span");
  summaryPill.className = "pill";
  summaryPill.textContent = `${filteredRows.length.toLocaleString()} / ${allRows.length.toLocaleString()} clips · ${(totalSec / 3600).toFixed(2)} h`;
  bar.appendChild(summaryPill);

  const activeStatus = el("filter-status").value;
  for (const st of STATUS_ORDER) {
    const n = counts[st] || 0;
    if (!n && activeStatus !== st) continue;
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `pill clickable st-${st}` + (activeStatus === st ? " active-filter" : "");
    pill.textContent = `${st}: ${n.toLocaleString()}`;
    pill.title = `Filter by ${st}`;
    pill.addEventListener("click", () => {
      el("filter-status").value = activeStatus === st ? "" : st;
      currentIndex = 0;
      applyFilters();
    });
    bar.appendChild(pill);
  }
}

function setMode(mode) {
  currentMode = mode;
  el("mode-review").classList.toggle("active", mode === "review");
  el("mode-list").classList.toggle("active", mode === "list");
  el("review-view").classList.toggle("hidden", mode !== "review");
  el("list-view").classList.toggle("hidden", mode !== "list");
  el("main-container").classList.toggle("wide", mode === "list");
  if (mode === "list") {
    el("r-audio").pause();
    listPage = Math.floor(currentIndex / PAGE_SIZE);
    renderList();
  } else {
    renderReview(false);
  }
}

function renderCurrentView(shouldAutoplay) {
  if (currentMode === "review") {
    renderReview(shouldAutoplay);
  } else {
    renderList();
  }
}

function renderReview(shouldAutoplay) {
  const total = filteredRows.length;
  el("total-filtered").textContent = total.toLocaleString();
  el("btn-undo").disabled = undoStack.length === 0;

  if (total === 0) {
    el("review-content").classList.add("hidden");
    el("review-empty").classList.remove("hidden");
    el("jump-index").value = 0;
    el("btn-prev").disabled = true;
    el("btn-next").disabled = true;
    el("r-audio").removeAttribute("src");
    el("r-audio").load();
    return;
  }

  el("review-content").classList.remove("hidden");
  el("review-empty").classList.add("hidden");
  currentIndex = Math.max(0, Math.min(currentIndex, total - 1));
  const row = filteredRows[currentIndex];

  el("jump-index").value = currentIndex + 1;
  el("jump-index").max = total;
  el("btn-prev").disabled = currentIndex === 0;
  el("btn-next").disabled = currentIndex >= total - 1;

  el("r-chunk-id").textContent = row.chunk_id;
  const stPill = el("r-status-pill");
  stPill.textContent = row.status || "candidate";
  stPill.className = `pill st-${row.status || "candidate"}`;

  const dur = row.duration ? `${parseFloat(row.duration).toFixed(2)}s` : "?";
  const parts = [row.language, row.content_type, dur, row.record_id].filter(Boolean);
  el("r-meta-info").textContent = parts.join(" · ");

  el("r-text").textContent = row.text || "(empty text)";
  el("r-note").value = row.review_note || "";

  for (const btn of el("action-buttons").querySelectorAll(".action-btn")) {
    btn.classList.toggle("current", btn.dataset.status === row.status);
  }

  const audioEl = el("r-audio");
  const missingEl = el("r-audio-missing");
  if (row.has_audio) {
    missingEl.classList.add("hidden");
    const nextSrc = `/api/audio/${encodeURIComponent(row.chunk_id)}`;
    if (audioEl.getAttribute("src") !== nextSrc) {
      audioEl.setAttribute("src", nextSrc);
      audioEl.load();
    }
    audioEl.playbackRate = playbackRate;
    if (shouldAutoplay && el("opt-autoplay").checked) {
      audioEl.currentTime = 0;
      audioEl.play().catch(() => {});
    }
  } else {
    audioEl.pause();
    audioEl.removeAttribute("src");
    audioEl.load();
    missingEl.textContent = `Audio file not found for ${row.chunk_id}`;
    missingEl.classList.remove("hidden");
  }
}

function renderList() {
  const tbody = el("list-tbody");
  tbody.innerHTML = "";
  const total = filteredRows.length;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  listPage = Math.max(0, Math.min(listPage, totalPages - 1));
  const start = listPage * PAGE_SIZE;
  const end = Math.min(total, start + PAGE_SIZE);

  for (let i = start; i < end; i++) {
    const row = filteredRows[i];
    const tr = document.createElement("tr");
    if (i === currentIndex) tr.className = "active-row";
    tr.addEventListener("click", () => {
      currentIndex = i;
      setMode("review");
      if (el("opt-autoplay").checked) {
        const audioEl = el("r-audio");
        audioEl.currentTime = 0;
        audioEl.play().catch(() => {});
      }
    });

    const tdNum = document.createElement("td");
    tdNum.className = "col-num";
    tdNum.textContent = String(i + 1);

    const tdId = document.createElement("td");
    tdId.className = "col-id";
    tdId.textContent = row.chunk_id;

    const tdText = document.createElement("td");
    tdText.className = "col-text";
    tdText.textContent = row.text || "";

    const tdDur = document.createElement("td");
    tdDur.className = "col-dur";
    tdDur.textContent = row.duration ? `${parseFloat(row.duration).toFixed(2)}s` : "";

    const tdLang = document.createElement("td");
    tdLang.textContent = row.language || "";

    const tdStatus = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `pill st-${row.status || "candidate"}`;
    badge.textContent = row.status || "candidate";
    tdStatus.appendChild(badge);

    const tdNote = document.createElement("td");
    tdNote.textContent = row.review_note || "";

    tr.append(tdNum, tdId, tdText, tdDur, tdLang, tdStatus, tdNote);
    tbody.appendChild(tr);
  }

  el("list-pager-info").textContent = total
    ? `Showing ${start + 1}–${end} of ${total.toLocaleString()} (page ${listPage + 1} / ${totalPages})`
    : "No matching clips";
  el("list-prev").disabled = listPage === 0;
  el("list-next").disabled = listPage >= totalPages - 1;
}

async function saveDecision(newStatus, { advance = true, recordUndo = true } = {}) {
  if (!filteredRows.length) return;
  const row = filteredRows[currentIndex];
  const note = el("r-note").value;
  const prevStatus = row.status;
  const prevNote = row.review_note;

  try {
    const resp = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chunk_id: row.chunk_id,
        status: newStatus,
        review_note: note,
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      showToast(err.error || "Failed to save", true);
      return;
    }
  } catch (err) {
    showToast("Network error while saving", true);
    return;
  }

  row.status = newStatus;
  row.review_note = note;
  if (recordUndo) {
    undoStack.push({ chunk_id: row.chunk_id, prevStatus, prevNote });
    if (undoStack.length > 50) undoStack.shift();
  }
  showToast(`Saved ${row.chunk_id} → ${newStatus}`);

  const statusFilter = el("filter-status").value;
  const removedFromQueue = Boolean(statusFilter && newStatus !== statusFilter);

  if (removedFromQueue) {
    applyFilters(null);
    if (currentMode === "review") renderReview(advance);
  } else {
    renderStats();
    if (advance && el("opt-autoadvance").checked && currentIndex < filteredRows.length - 1) {
      currentIndex += 1;
      renderReview(true);
    } else {
      renderReview(false);
    }
  }
}

async function undoLast() {
  if (!undoStack.length) return;
  const last = undoStack.pop();
  const row = allRows.find((r) => r.chunk_id === last.chunk_id);
  if (!row) return;

  try {
    const resp = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chunk_id: row.chunk_id,
        status: last.prevStatus,
        review_note: last.prevNote,
      }),
    });
    if (!resp.ok) {
      showToast("Failed to undo", true);
      return;
    }
  } catch (err) {
    showToast("Network error while undoing", true);
    return;
  }

  row.status = last.prevStatus;
  row.review_note = last.prevNote;
  applyFilters(row.chunk_id);
  if (currentMode === "review") renderReview(false);
  showToast(`Undid ${row.chunk_id} → ${last.prevStatus}`);
}

function goDelta(delta) {
  if (!filteredRows.length) return;
  const next = Math.max(0, Math.min(filteredRows.length - 1, currentIndex + delta));
  if (next === currentIndex) return;
  currentIndex = next;
  renderReview(true);
}

async function init() {
  el("opt-autoplay").checked = loadBoolPref("fs_autoplay", true);
  el("opt-autoadvance").checked = loadBoolPref("fs_autoadvance", true);

  const resp = await fetch("/api/data");
  const data = await resp.json();
  el("meta-path").textContent = data.metadata_path;
  allRows = data.rows;
  populateSelect(el("filter-language"), data.languages, "All languages");
  populateSelect(el("filter-content"), data.content_types, "All content");
  populateSelect(el("filter-status"), STATUS_ORDER, "All statuses");
  applyFilters();
}

// Event bindings
el("mode-review").addEventListener("click", () => setMode("review"));
el("mode-list").addEventListener("click", () => setMode("list"));

el("filter-language").addEventListener("change", () => { currentIndex = 0; applyFilters(); });
el("filter-content").addEventListener("change", () => { currentIndex = 0; applyFilters(); });
el("filter-status").addEventListener("change", () => { currentIndex = 0; applyFilters(); });
el("filter-search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { currentIndex = 0; applyFilters(); }, 150);
});

el("opt-autoplay").addEventListener("change", (e) => {
  localStorage.setItem("fs_autoplay", e.target.checked ? "1" : "0");
});
el("opt-autoadvance").addEventListener("change", (e) => {
  localStorage.setItem("fs_autoadvance", e.target.checked ? "1" : "0");
});

el("btn-prev").addEventListener("click", () => goDelta(-1));
el("btn-next").addEventListener("click", () => goDelta(1));
el("btn-undo").addEventListener("click", () => undoLast());

el("jump-index").addEventListener("change", (e) => {
  const n = parseInt(e.target.value, 10);
  if (!Number.isNaN(n) && filteredRows.length) {
    currentIndex = Math.max(0, Math.min(filteredRows.length - 1, n - 1));
    renderReview(true);
  }
});

el("btn-replay").addEventListener("click", () => {
  const audioEl = el("r-audio");
  if (!audioEl.getAttribute("src")) return;
  audioEl.currentTime = 0;
  audioEl.playbackRate = playbackRate;
  audioEl.play().catch(() => {});
});

for (const btn of document.querySelectorAll(".speed-btn")) {
  btn.addEventListener("click", () => {
    playbackRate = parseFloat(btn.dataset.rate);
    el("r-audio").playbackRate = playbackRate;
    for (const b of document.querySelectorAll(".speed-btn")) {
      b.classList.toggle("active", b === btn);
    }
  });
}

for (const btn of el("action-buttons").querySelectorAll(".action-btn")) {
  btn.addEventListener("click", () => saveDecision(btn.dataset.status, { advance: true }));
}

el("btn-save-note").addEventListener("click", () => {
  if (!filteredRows.length) return;
  saveDecision(filteredRows[currentIndex].status || "candidate", { advance: false });
});

el("list-prev").addEventListener("click", () => {
  if (listPage > 0) { listPage -= 1; renderList(); }
});
el("list-next").addEventListener("click", () => {
  listPage += 1;
  renderList();
});

document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  const inField = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

  if (tag === "TEXTAREA" && (e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    if (filteredRows.length) {
      saveDecision(filteredRows[currentIndex].status || "candidate", { advance: false });
    }
    return;
  }
  if (inField) {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;

  const key = e.key.toLowerCase();
  if (key === "/") {
    e.preventDefault();
    el("filter-search").focus();
    return;
  }
  if (key === "l") {
    e.preventDefault();
    setMode(currentMode === "review" ? "list" : "review");
    return;
  }
  if (currentMode !== "review") return;

  if (e.code === "Space") {
    e.preventDefault();
    const audioEl = el("r-audio");
    if (!audioEl.getAttribute("src")) return;
    if (audioEl.paused) {
      audioEl.playbackRate = playbackRate;
      audioEl.play().catch(() => {});
    } else {
      audioEl.pause();
    }
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    goDelta(-1);
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    goDelta(1);
  } else if (key === "a" || key === "1") {
    e.preventDefault();
    saveDecision("accepted", { advance: true });
  } else if (key === "r" || key === "2") {
    e.preventDefault();
    saveDecision("rejected", { advance: true });
  } else if (key === "n" || key === "3") {
    e.preventDefault();
    saveDecision("needs_review", { advance: true });
  } else if (key === "t" || key === "4") {
    e.preventDefault();
    saveDecision("timing_mismatch", { advance: true });
  } else if (key === "c" || key === "5") {
    e.preventDefault();
    saveDecision("candidate", { advance: true });
  } else if (key === "z") {
    e.preventDefault();
    undoLast();
  }
});

init();
</script>
</body>
</html>
"""


def read_metadata(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for required in ("status", "review_note"):
        if required not in fieldnames:
            fieldnames.append(required)
    for row in rows:
        row.setdefault("status", RecordStatus.CANDIDATE.value)
        row.setdefault("review_note", "")
    return rows, fieldnames


def write_metadata(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with write_and_rename(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def row_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["chunk_id"]: row for row in rows if row.get("chunk_id")}


def resolve_audio_path(metadata_path: Path, audio_path: str) -> Path:
    path = Path(audio_path)
    if path.is_absolute():
        return path
    repo_relative = Path.cwd() / path
    if repo_relative.exists():
        return repo_relative
    return metadata_path.parent / path


def media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".ogg":
        return "audio/ogg"
    if suffix == ".flac":
        return "audio/flac"
    return "audio/wav"


def filter_rows(
    rows: list[dict[str, str]],
    *,
    language: str = "",
    content_type: str = "",
    status: str = "",
    query: str = "",
) -> list[dict[str, str]]:
    normalized_query = query.casefold().strip()
    filtered = []
    for row in rows:
        if language and row.get("language") != language:
            continue
        if content_type and row.get("content_type") != content_type:
            continue
        if status and row.get("status") != status:
            continue
        if normalized_query:
            haystack = " ".join(
                [
                    row.get("chunk_id", ""),
                    row.get("record_id", ""),
                    row.get("catalog_id", ""),
                    row.get("text", ""),
                    row.get("review_note", ""),
                ]
            ).casefold()
            if normalized_query not in haystack:
                continue
        filtered.append(row)
    return filtered


def _serialize_row(row: dict[str, str], audio_path: Path | None) -> dict[str, Any]:
    return {
        "chunk_id": row.get("chunk_id", ""),
        "text": row.get("text", ""),
        "language": row.get("language", ""),
        "content_type": row.get("content_type", ""),
        "catalog_id": row.get("catalog_id", ""),
        "record_id": row.get("record_id", ""),
        "duration": row.get("duration", ""),
        "status": row.get("status") or RecordStatus.CANDIDATE.value,
        "review_note": row.get("review_note", ""),
        "has_audio": bool(audio_path and audio_path.is_file()),
    }


def build_app(metadata_path: Path) -> Flask:
    metadata_path = metadata_path.resolve()
    rows, fieldnames = read_metadata(metadata_path)
    rows_by_id = row_lookup(rows)
    audio_paths = {
        chunk_id: resolve_audio_path(metadata_path, row.get("chunk_audio", ""))
        for chunk_id, row in rows_by_id.items()
    }
    write_lock = threading.Lock()

    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return Response(PAGE_HTML, mimetype="text/html; charset=utf-8")

    @app.get("/api/data")
    def api_data() -> Response:
        languages = sorted({row.get("language", "") for row in rows if row.get("language")})
        content_types = sorted(
            {row.get("content_type", "") for row in rows if row.get("content_type")}
        )
        status_counts = Counter(row.get("status") or RecordStatus.CANDIDATE.value for row in rows)
        payload = {
            "metadata_path": str(metadata_path),
            "languages": languages,
            "content_types": content_types,
            "status_counts": dict(status_counts),
            "rows": [_serialize_row(row, audio_paths.get(row.get("chunk_id", ""))) for row in rows],
        }
        return jsonify(payload)

    @app.post("/api/review")
    def api_review() -> tuple[Response, int] | Response:
        body = request.get_json(silent=True) or {}
        chunk_id = str(body.get("chunk_id", "")).strip()
        status = str(body.get("status", "")).strip()
        review_note = str(body.get("review_note", ""))

        if not chunk_id or chunk_id not in rows_by_id:
            return jsonify({"error": f"Unknown chunk_id: {chunk_id}"}), 404
        if status not in VALID_STATUSES:
            return jsonify({"error": f"Invalid status: {status}"}), 400

        with write_lock:
            row = rows_by_id[chunk_id]
            row["status"] = status
            row["review_note"] = review_note
            write_metadata(metadata_path, rows, fieldnames)

        return jsonify({"ok": True, "chunk_id": chunk_id, "status": status})

    @app.get("/api/audio/<path:chunk_id>")
    def api_audio(chunk_id: str) -> Response:
        path = audio_paths.get(chunk_id)
        if not path or not path.is_file():
            abort(404)
        return send_file(path, mimetype=media_type(path), conditional=True)

    return app


def run_review_ui(metadata_path: Path, *, host: str, port: int, debug: bool) -> None:
    app = build_app(metadata_path)
    app.run(host=host, port=port, debug=debug)
