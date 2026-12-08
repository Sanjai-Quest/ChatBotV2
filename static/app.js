(function () {
  "use strict";

  const WAKING_THRESHOLD_MS = 4000;
  const REQUEST_TIMEOUT_MS = 120000;

  const PATH_LABELS = {
    no_cache: "Without Redis",
    first_miss: "With Redis, first request",
    already_cached: "With Redis (already cached)",
    repeat_hit: "With Redis, repeat (hit)",
  };

  const NOT_STORED_MESSAGES = {
    non_cacheable_intent: "Not cached: this intent depends on account or order state.",
    low_confidence: "Not cached: classifier confidence was below threshold (fallback reply).",
    llm_fallback: "Not cached: the LLM call failed and returned a fallback reply.",
    redis_error: "Not cached: Redis was unavailable during this request.",
    cache_bypassed: "Not cached: cache was bypassed.",
  };

  const form = document.getElementById("chat-form");
  const input = document.getElementById("query-input");
  const runBtn = document.getElementById("run-btn");
  const statusLine = document.getElementById("status-line");
  const resultsSection = document.getElementById("results-section");
  const barsContainer = document.getElementById("bars-container");
  const notStoredNote = document.getElementById("not-stored-note");
  const speedupSummary = document.getElementById("speedup-summary");
  const answerMeta = document.getElementById("answer-meta");
  const answerText = document.getElementById("answer-text");
  const sessionSection = document.getElementById("session-section");
  const sessionTbody = document.getElementById("session-tbody");

  const metaProvider = document.getElementById("meta-provider");
  const metaModel = document.getElementById("meta-model");
  const metaRegion = document.getElementById("meta-region");
  const repoWrap = document.getElementById("repo-wrap");
  const repoLink = document.getElementById("repo-link");

  const sessionHistory = {
    no_cache: [],
    first_miss: [],
    already_cached: [],
    repeat_hit: [],
  };

  function setStatus(text, isError) {
    statusLine.textContent = text;
    if (isError) {
      statusLine.classList.add("status-error");
    } else {
      statusLine.classList.remove("status-error");
    }
  }

  function median(values) {
    if (!values.length) {
      return null;
    }
    const sorted = values.slice().sort(function (a, b) {
      return a - b;
    });
    const mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 0) {
      return (sorted[mid - 1] + sorted[mid]) / 2;
    }
    return sorted[mid];
  }

  async function fetchWithWakingNotice(url, options, label) {
    const controller = new AbortController();
    const timeoutId = window.setTimeout(function () {
      controller.abort();
    }, REQUEST_TIMEOUT_MS);

    const wakingId = window.setTimeout(function () {
      setStatus("Server is waking up (free tier, can take about a minute)...", false);
    }, WAKING_THRESHOLD_MS);

    if (label) {
      setStatus(label, false);
    }

    const t0 = performance.now();
    try {
      const resp = await fetch(url, Object.assign({}, options, { signal: controller.signal }));
      const rawText = await resp.text();
      const browserTotalMs = performance.now() - t0;

      let data = {};
      if (rawText) {
        try {
          data = JSON.parse(rawText);
        } catch (_err) {
          data = { detail: rawText };
        }
      }

      if (resp.status === 429) {
        const retryHeader = resp.headers.get("Retry-After");
        const retrySec = data.retry_after_seconds || retryHeader || "a few";
        const msg = data.detail || "Rate limit exceeded.";
        const err = new Error(msg + " Retry after " + retrySec + "s.");
        err.isRateLimit = true;
        throw err;
      }

      if (!resp.ok) {
        const errMsg = data.detail || "Request failed with status " + resp.status + ".";
        throw new Error(errMsg);
      }

      return { data: data, browserTotalMs: browserTotalMs };
    } finally {
      window.clearTimeout(wakingId);
      window.clearTimeout(timeoutId);
    }
  }

  function buildSegments(timings) {
    const specs = [
      { key: "cache_get_ms", label: "Redis lookup", cls: "seg-redis" },
      { key: "classify_ms", label: "classify", cls: "seg-classify" },
      { key: "llm_ms", label: "LLM", cls: "seg-llm" },
      { key: "cache_set_ms", label: "Redis store", cls: "seg-redis" },
    ];
    const out = [];
    for (let i = 0; i < specs.length; i++) {
      const spec = specs[i];
      const val = timings[spec.key];
      if (val !== null && val !== undefined) {
        out.push({
          label: spec.label,
          ms: Number(val),
          cls: spec.cls,
        });
      }
    }
    return out;
  }

  function renderBars(rows) {
    barsContainer.textContent = "";
    const maxServerMs = Math.max(
      1,
      rows.reduce(function (acc, row) {
        return Math.max(acc, Number(row.data.timings.server_total_ms) || 0);
      }, 0)
    );

    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      const d = row.data;
      const serverMs = Number(d.timings.server_total_ms);
      const browserMs = Number(row.browserTotalMs);
      const overheadMs = Math.max(0, browserMs - serverMs);
      const isFailed = Boolean(d.fallback || d.redis_error);

      const rowEl = document.createElement("div");
      rowEl.className = "bar-row";

      const headerEl = document.createElement("div");
      headerEl.className = "bar-header";

      const titleEl = document.createElement("span");
      titleEl.className = "bar-title";
      titleEl.textContent = row.label + (isFailed ? " [failed]" : "");

      const totalsEl = document.createElement("span");
      totalsEl.className = "bar-totals";
      totalsEl.textContent =
        "server: " +
        serverMs.toFixed(2) +
        " ms | browser: " +
        browserMs.toFixed(1) +
        " ms (net+overhead: " +
        overheadMs.toFixed(1) +
        " ms)";

      headerEl.appendChild(titleEl);
      headerEl.appendChild(totalsEl);
      rowEl.appendChild(headerEl);

      const trackEl = document.createElement("div");
      trackEl.className = "bar-track";

      const segments = buildSegments(d.timings);
      for (let j = 0; j < segments.length; j++) {
        const seg = segments[j];
        const pct = Math.max(0, (seg.ms / maxServerMs) * 100);
        const segEl = document.createElement("div");
        segEl.className = "bar-segment " + seg.cls;
        segEl.style.width = pct.toFixed(3) + "%";
        segEl.title = seg.label + ": " + seg.ms.toFixed(2) + " ms";
        trackEl.appendChild(segEl);
      }

      rowEl.appendChild(trackEl);

      const stageTextParts = segments.map(function (seg) {
        return seg.label + ": " + seg.ms.toFixed(2) + " ms";
      });
      if (d.redis_error) {
        stageTextParts.push("redis_error=true");
      }
      if (d.fallback) {
        stageTextParts.push("fallback=true");
      }

      const labelsEl = document.createElement("div");
      labelsEl.className = "stage-labels";
      labelsEl.textContent = stageTextParts.join(" | ");
      rowEl.appendChild(labelsEl);

      barsContainer.appendChild(rowEl);
    }
  }

  function renderSessionTable() {
    sessionTbody.textContent = "";
    const keys = ["no_cache", "first_miss", "already_cached", "repeat_hit"];
    let anyEntries = false;

    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const entries = sessionHistory[k];
      if (!entries.length) {
        continue;
      }
      anyEntries = true;

      const valid = entries.filter(function (e) {
        return !e.failed;
      });
      const failedCount = entries.length - valid.length;
      const medServer = median(
        valid.map(function (e) {
          return e.serverMs;
        })
      );
      const medBrowser = median(
        valid.map(function (e) {
          return e.browserMs;
        })
      );

      const tr = document.createElement("tr");

      const tdPath = document.createElement("td");
      tdPath.textContent = PATH_LABELS[k] + (failedCount ? " (" + failedCount + " failed excluded)" : "");

      const tdN = document.createElement("td");
      tdN.textContent = String(valid.length);

      const tdServer = document.createElement("td");
      tdServer.textContent = medServer !== null ? medServer.toFixed(2) : "—";

      const tdBrowser = document.createElement("td");
      tdBrowser.textContent = medBrowser !== null ? medBrowser.toFixed(1) : "—";

      tr.appendChild(tdPath);
      tr.appendChild(tdN);
      tr.appendChild(tdServer);
      tr.appendChild(tdBrowser);
      sessionTbody.appendChild(tr);
    }

    sessionSection.hidden = !anyEntries;
  }

  function recordSample(key, row) {
    sessionHistory[key].push({
      serverMs: Number(row.data.timings.server_total_ms),
      browserMs: Number(row.browserTotalMs),
      failed: Boolean(row.data.fallback || row.data.redis_error),
    });
  }

  async function loadHealthMeta() {
    try {
      const result = await fetchWithWakingNotice("/healthz", { method: "GET" }, null);
      const d = result.data;
      if (d.provider) {
        metaProvider.textContent = d.provider;
      }
      if (d.model) {
        metaModel.textContent = d.model;
      }
      if (d.region) {
        metaRegion.textContent = d.region;
      }
      if (d.repo_url) {
        repoLink.href = d.repo_url;
        repoLink.textContent = d.repo_url;
      } else {
        repoWrap.textContent = "Repository: local workspace";
      }
      setStatus("Idle.", false);
    } catch (_err) {
      setStatus("Server check failed; enter a question to retry.", true);
    }
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    const message = input.value.trim();
    if (!message) {
      setStatus("Please enter a support question.", true);
      return;
    }

    runBtn.disabled = true;
    notStoredNote.hidden = true;
    speedupSummary.hidden = true;

    const payload = JSON.stringify({ message: message });
    const reqInit = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
    };

    try {
      // A: Without Redis
      const resA = await fetchWithWakingNotice(
        "/chat?cache=false",
        reqInit,
        "Running 1/3: Without Redis..."
      );
      const rowA = { key: "no_cache", label: PATH_LABELS.no_cache, data: resA.data, browserTotalMs: resA.browserTotalMs };

      // B: With Redis
      const resB = await fetchWithWakingNotice(
        "/chat",
        reqInit,
        "Running 2/3: With Redis..."
      );
      const bWasHit = resB.data.source === "cache";
      const keyB = bWasHit ? "already_cached" : "first_miss";
      const rowB = { key: keyB, label: PATH_LABELS[keyB], data: resB.data, browserTotalMs: resB.browserTotalMs };

      const rows = [rowA, rowB];
      recordSample("no_cache", rowA);
      recordSample(keyB, rowB);

      let hitRow = bWasHit ? rowB : null;

      // C: Repeat only if B was a miss and stored=true
      if (!bWasHit && resB.data.stored === true) {
        const resC = await fetchWithWakingNotice(
          "/chat",
          reqInit,
          "Running 3/3: With Redis, repeat (hit)..."
        );
        const rowC = {
          key: "repeat_hit",
          label: PATH_LABELS.repeat_hit,
          data: resC.data,
          browserTotalMs: resC.browserTotalMs,
        };
        rows.push(rowC);
        recordSample("repeat_hit", rowC);
        if (resC.data.source === "cache") {
          hitRow = rowC;
        }
      } else if (!bWasHit && resB.data.stored === false) {
        const reasonKey = resB.data.not_stored_reason;
        notStoredNote.textContent =
          NOT_STORED_MESSAGES[reasonKey] || "Not cached (" + String(reasonKey || "unknown") + ").";
        notStoredNote.hidden = false;
      }

      renderBars(rows);

      if (hitRow) {
        const hitServer = Math.max(0.001, Number(hitRow.data.timings.server_total_ms));
        const noCacheServer = Number(rowA.data.timings.server_total_ms);
        const ratio = (noCacheServer / hitServer).toFixed(1);
        speedupSummary.textContent =
          "Hit was " + ratio + "x faster than without Redis (this run).";
        speedupSummary.hidden = false;
      }

      const dB = resB.data;
      answerMeta.textContent =
        "intent=" +
        dB.intent +
        " | confidence=" +
        Number(dB.confidence).toFixed(4) +
        " | source=" +
        dB.source;
      answerText.textContent = dB.answer;

      resultsSection.hidden = false;
      renderSessionTable();
      setStatus("Done.", false);
    } catch (err) {
      setStatus(err && err.message ? err.message : "Request failed.", true);
    } finally {
      runBtn.disabled = false;
    }
  });

  loadHealthMeta();
})();
