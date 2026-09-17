(function () {
  "use strict";

  function showBootError(err) {
    var workspace = document.getElementById("workspace");
    var msg = err && err.stack ? err.stack : String(err);
    if (workspace) {
      workspace.innerHTML =
        '<div class="error"><strong>Demo failed to load.</strong>' +
        '<pre style="white-space:pre-wrap">' +
        String(msg).replace(/&/g, "&amp;").replace(/</g, "&lt;") +
        "</pre></div>";
    }
    if (window.console && console.error) console.error(err);
  }

  try {
    /* ── utilities ─────────────────────────────────────────────────────── */

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }
    function truncate(s, n) {
      s = String(s || "");
      return s.length > n ? s.slice(0, n) + "…" : s;
    }
    function conciseAnswer(text, maxLen) {
      text = String(text || "").replace(/\s+/g, " ").trim();
      if (!text) return "(missing)";
      maxLen = maxLen || 500;
      if (text.length <= maxLen) return text;
      var cut = text.slice(0, maxLen);
      var stop = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("; "));
      if (stop > maxLen * 0.55) return cut.slice(0, stop + 1);
      return cut.replace(/\s+\S*$/, "") + "…";
    }

    /* ── evidence-ID grounding validator ──────────────────────────────── */

    /**
     * Validates that every evidence_id referenced in answer_space
     * exists in this query's evidence_links.
     *
     * Returns { valid: bool, violations: [{where, eid}] }
     * Logs to console.warn in development without exposing to UI.
     */
    function validateGrounding(queryId, answerSpace, validEidSet) {
      var violations = [];

      function check(where, eids) {
        (eids || []).forEach(function (eid) {
          if (!validEidSet.has(eid)) {
            violations.push({ where: where, eid: eid });
          }
        });
      }

      (answerSpace.similar_cases || []).forEach(function (c) {
        check("similar_case[" + c.case_id + "].key_evidence_ids", c.key_evidence_ids);
        (c.shared_facts || []).forEach(function (f) {
          check("similar_case[" + c.case_id + "].shared_facts", f.evidence_ids);
        });
        (c.different_facts || []).forEach(function (f) {
          check("similar_case[" + c.case_id + "].different_facts", f.evidence_ids);
        });
      });
      (answerSpace.outcome_space || []).forEach(function (g) {
        check("outcome_space[" + g.outcome_type + "]", g.supporting_evidence_ids);
      });
      (answerSpace.legal_rules || []).forEach(function (r) {
        check("legal_rule", r.supporting_evidence_ids);
      });
      var fc = answerSpace.fact_comparison || {};
      (fc.cases || []).forEach(function (c) {
        if (c.case_id === "user") return;
        Object.keys(c.cells || {}).forEach(function (fact) {
          check("fc[" + c.case_id + "][" + fact + "]", (c.cells[fact] || {}).evidence_ids);
        });
      });

      if (violations.length) {
        console.warn(
          "[Q" + queryId + "] answer_space grounding violations (" + violations.length + "):",
          violations.map(function (v) { return v.where + " → '" + v.eid + "'"; }).join("; ")
        );
      } else {
        console.log("[Q" + queryId + "] answer_space grounding: OK");
      }
      return { valid: violations.length === 0, violations: violations };
    }

    /* ── label maps ────────────────────────────────────────────────────── */

    var VIEW_LABEL = {
      evidence_view: "Evidence cards",
      timeline:      "Chronological timeline",
      network:       "Relationship graph",
      map:           "Data flow diagram",
      matrix:        "Comparison matrix",
      statute_tree:  "Rights hierarchy tree",
      decision_tree: "Legal decision tree",
    };
    var TYPE_WHY = {
      temporal:    "Temporal narrative → chronological sequence grounded in the hypo and answer.",
      geographic:  "Control/custody narrative → chain-of-control diagram.",
      comparison:  "Comparison question → qualitative matrix of what is / is not established.",
      relational:  "Party/doctrine relations → hierarchical relationship graph with evidence links.",
      contractual: "Contract structure → rights hierarchy tree showing granted rights and conditions.",
      analytical:  "Multi-step legal test → decision tree showing permitted and prohibited paths.",
      process:     "Process/flow question → data flow diagram showing custody and handoffs.",
      comparative: "Comparative question → qualitative matrix of what is / is not established.",
    };

    /* ── tab button style ───────────────────────────────────────────────── */

    function tabStyle(active) {
      return "padding:8px 18px;border-radius:8px 8px 0 0;border:none;cursor:pointer;" +
        "font-size:13px;font-weight:600;transition:background .12s;" +
        (active
          ? "background:#4f46e5;color:#fff"
          : "background:#f1f5f9;color:#475569");
    }

    /* ── boot ─────────────────────────────────────────────────────────── */

    var workspace = document.getElementById("workspace");
    var statusEl  = document.getElementById("load-status");
    var nav       = document.getElementById("q-nav");
    var bundle    = window.ANSWER_VIZ_BUNDLE;

    if (!workspace) throw new Error("Missing #workspace element");
    workspace.innerHTML = "";

    if (!bundle || !bundle.queries || !bundle.queries.length) {
      workspace.innerHTML =
        '<div class="error">Could not load demo data. ' +
        'Serve this folder with <code>python3 -m http.server 8765</code> ' +
        'and open <code>http://127.0.0.1:8765/answer-viz.html</code>.</div>';
      if (statusEl) statusEl.textContent = "Bundle missing";
      return;
    }
    if (!window.VizRenderers) {
      workspace.innerHTML = '<div class="error">viz-renderers.js failed to load.</div>';
      if (statusEl) statusEl.textContent = "Renderers missing";
      return;
    }
    if (!nav) throw new Error("Missing #q-nav element");

    var byId = {};
    bundle.queries.forEach(function (spec) { byId[String(spec.query_id)] = spec; });

    /* ── main render function ───────────────────────────────────────────── */

    function renderQuery(qid) {
      var spec = byId[String(qid)];
      if (!spec) return;

      var src     = spec._source || {};
      var primary = spec.primary_view || {};
      var pLabel  = VIEW_LABEL[(primary.type)] || primary.type || "Visualization";
      var limited = !!spec.limited_evidence;
      var answer  = conciseAnswer(src.generated_answer || spec.fallback_text || "");
      var as      = spec.answer_space || null;

      /* nav button active state */
      [].slice.call(nav.querySelectorAll("button")).forEach(function (b) {
        b.classList.toggle("active", b.getAttribute("data-qid") === String(qid));
      });

      /* ── build evidence map ─────────────────────────────────────────── */
      var evidenceById = {};
      var validEidSet  = new Set ? new Set() : { _s: {}, has: function(k){ return !!this._s[k]; }, add: function(k){ this._s[k]=true; } };
      (spec.evidence_links || []).forEach(function (e) {
        evidenceById[e.evidence_id] = e;
        if (validEidSet.add) validEidSet.add(e.evidence_id);
        else validEidSet._s[e.evidence_id] = true;
      });

      /* ── validate grounding ─────────────────────────────────────────── */
      if (as) validateGrounding(qid, as, validEidSet);

      /* ── detect which exploration tabs are available ─────────────────── */
      var hasSC  = as && as.similar_cases  && as.similar_cases.length  > 0;
      var hasOS  = as && as.outcome_space   && as.outcome_space.length  > 0;
      var hasFC  = as && as.fact_comparison && (as.fact_comparison.facts || []).length > 0;
      var hasViz = !!(primary && primary.type);
      var hasAny = hasSC || hasOS || hasFC || hasViz;

      /* ── scenario band ──────────────────────────────────────────────── */
      var scenarioHtml = "";
      if (as && as.user_scenario) {
        var us = as.user_scenario;
        scenarioHtml += '<div class="scenario-band" style="' +
          'background:#f0f4ff;border:1.5px solid #6366f1;border-radius:10px;' +
          'padding:14px 18px;margin:0 0 0">';
        scenarioHtml += '<div style="font-weight:700;color:#4338ca;font-size:13.5px;margin-bottom:8px">' +
          'Your Scenario</div>';
        if (us.legal_issues && us.legal_issues.length) {
          scenarioHtml += '<div style="margin-bottom:6px"><span style="font-size:11.5px;font-weight:600;color:#4338ca;margin-right:6px">Key legal issues:</span>';
          us.legal_issues.forEach(function (iss) {
            scenarioHtml += '<span style="display:inline-block;background:#e0e7ff;color:#3730a3;border-radius:5px;' +
              'padding:2px 8px;font-size:11.5px;margin:2px 3px">' + esc(iss) + '</span>';
          });
          scenarioHtml += '</div>';
        }
        if (us.facts && us.facts.length) {
          scenarioHtml += '<div style="margin-top:6px">' +
            '<span style="font-size:11.5px;font-weight:600;color:#4338ca">Known facts:</span>' +
            '<ul style="margin:3px 0 0;padding-left:18px;font-size:12px;color:#334155">';
          us.facts.forEach(function (f) {
            var eids = (f.evidence_ids || []).join(", ");
            scenarioHtml += '<li>' + esc(f.fact) +
              (eids ? ' <span style="font-size:10.5px;color:#94a3b8">[' + esc(eids) + ']</span>' : '') +
              '</li>';
          });
          scenarioHtml += '</ul></div>';
        }
        if (as.missing_facts && as.missing_facts.length) {
          scenarioHtml += '<details style="margin-top:8px"><summary style="font-size:11.5px;color:#64748b;cursor:pointer">' +
            'Unresolved / missing facts (' + as.missing_facts.length + ')</summary>' +
            '<ul style="margin:4px 0 0;padding-left:18px;font-size:12px;color:#92400e">';
          as.missing_facts.forEach(function (mf) {
            scenarioHtml += '<li>' + esc(mf) + '</li>';
          });
          scenarioHtml += '</ul></details>';
        }
        scenarioHtml += '</div>';
      }

      /* ── tab bar ────────────────────────────────────────────────────── */
      var firstTab = hasSC ? "sc" : hasOS ? "os" : hasFC ? "fc" : "viz";
      var tabBarHtml = "";
      if (hasAny) {
        tabBarHtml = '<div class="explore-tab-bar" style="display:flex;gap:4px;padding:12px 0 0;border-bottom:2px solid #e2e8f0;margin-bottom:0">';
        if (hasSC) {
          var scCount = as.similar_cases.length;
          tabBarHtml += '<button type="button" class="etab" data-tab="sc" style="' + tabStyle(firstTab==="sc") + '">' +
            'Similar Cases <span style="opacity:.7;font-size:11px">(' + scCount + ')</span></button>';
        }
        if (hasOS) {
          tabBarHtml += '<button type="button" class="etab" data-tab="os" style="' + tabStyle(firstTab==="os") + '">Outcome Space</button>';
        }
        if (hasFC) {
          tabBarHtml += '<button type="button" class="etab" data-tab="fc" style="' + tabStyle(firstTab==="fc") + '">Fact Comparison</button>';
        }
        if (hasViz) {
          tabBarHtml += '<button type="button" class="etab" data-tab="viz" style="' + tabStyle(firstTab==="viz") + '">' +
            'Relationship View</button>';
        }
        tabBarHtml += '</div>';
      }

      /* ── main HTML shell ────────────────────────────────────────────── */
      workspace.innerHTML =
        '<section class="card" id="query-' + esc(String(qid)) + '">' +

        /* header */
        '<div class="card-head">' +
          '<strong style="font-family:Georgia,serif">Query ' + esc(String(qid)) + '</strong>' +
          '<span class="badge ink">' + esc(spec.query_type || "—") + '</span>' +
          (limited ? '<span class="badge warn">Limited Evidence</span>'
                   : '<span class="badge ok">Evidence-backed</span>') +
          '<span style="font-size:13.5px;font-weight:700;color:#334155">' + esc(spec.title || "") + '</span>' +
        '</div>' +

        /* query text */
        '<div style="padding:12px 18px 0">' +
          '<div class="lbl" style="font-size:11.5px;font-weight:700;color:#64748b;margin-bottom:4px">Query</div>' +
          '<p class="body" style="font-size:13.5px;color:#1e293b;margin:0 0 12px">' +
            esc(truncate(src.query || "(missing)", 900)) +
          '</p>' +
        '</div>' +

        /* scenario band */
        (scenarioHtml ? '<div style="padding:0 18px 12px">' + scenarioHtml + '</div>' : '') +

        /* explore heading */
        (hasAny ?
          '<div style="padding:4px 18px 0">' +
            '<div style="font-weight:700;font-size:14px;color:#1e293b;margin-bottom:4px">Explore the Answer Space</div>' +
            '<div style="font-size:12px;color:#64748b;margin-bottom:6px">Select a case, outcome, or fact to inspect its evidence in the panel on the right.</div>' +
            tabBarHtml +
          '</div>'
        : '') +

        /* exploration two-column zone */
        (hasAny ?
          '<div style="display:grid;grid-template-columns:1fr 320px;gap:0;min-height:300px">' +

          /* left: panels */
          '<div style="padding:16px 18px;border-right:1px solid #e2e8f0;overflow:auto">' +
            (hasSC ? '<div class="etab-panel" data-panel="sc"></div>' : '') +
            (hasOS ? '<div class="etab-panel" data-panel="os" style="display:none"></div>' : '') +
            (hasFC ? '<div class="etab-panel" data-panel="fc" style="display:none"></div>' : '') +
            (hasViz ? '<div class="etab-panel" data-panel="viz" style="display:' + (firstTab==="viz"?"":"none") + '">' +
                        '<div class="viz-mount primary-mount"></div>' +
                        '<div class="selection-panel selection" style="margin-top:12px;font-size:12.5px;color:#64748b;padding:10px;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0">Select a node or edge to inspect explanation and evidence.</div>' +
                      '</div>'
            : '') +
          '</div>' +

          /* right: evidence panel */
          '<aside style="padding:16px;background:#fafafa;overflow:auto">' +
            '<div style="font-weight:700;font-size:13px;color:#334155;margin-bottom:10px;border-bottom:1px solid #e2e8f0;padding-bottom:6px">Evidence / Details</div>' +
            '<div class="ev-detail-area" style="margin-bottom:14px;padding:10px;border-radius:8px;background:#fff;border:1px solid #e2e8f0;font-size:12.5px;color:#64748b">' +
              'Select a case, outcome, or matrix cell to inspect evidence.' +
            '</div>' +
            '<div class="ev-list-area" style="max-height:50vh;overflow:auto"></div>' +
          '</aside>' +

          '</div>'
        : '') +

        /* generated answer (collapsible, secondary) */
        '<details class="about" style="margin:0;border-top:1px solid #e2e8f0">' +
          '<summary style="padding:12px 18px;cursor:pointer;font-size:13px;font-weight:600;color:#475569">Generated Answer (Gemini)</summary>' +
          '<div style="padding:0 18px 14px">' +
            (limited ? '<div class="limited-banner" style="margin-bottom:8px"><strong>Limited Evidence</strong> — retrieved documents do not support a confident ruling.</div>' : '') +
            '<p class="body" style="font-size:13px;color:#334155">' + esc(answer) + '</p>' +
            /* established / not-established */
            '<div class="fact-grid">' +
              '<div class="fact-box yes"><h5>Supported by retrieved evidence</h5><ul class="est-list"></ul></div>' +
              '<div class="fact-box no"><h5>Not established</h5><ul class="not-list"></ul></div>' +
            '</div>' +
          '</div>' +
        '</details>' +

        /* about / limitations (collapsible) */
        '<details class="about" style="border-top:1px solid #e2e8f0">' +
          '<summary style="padding:12px 18px;cursor:pointer;font-size:13px;font-weight:600;color:#475569">About this visualization</summary>' +
          '<div style="padding:0 18px 14px">' +
            '<p style="margin:4px 0;font-size:12.5px"><strong>Why this format:</strong> ' +
              esc(TYPE_WHY[spec.query_type] || "Query-dependent structured view.") + '</p>' +
            '<p style="margin:4px 0;color:#64748b;font-size:12px">' + esc(spec.summary || "") + '</p>' +
            '<ul class="lim-list" style="margin:6px 0 0;padding-left:18px;color:#9a3412;font-size:12px"></ul>' +
          '</div>' +
        '</details>' +

        /* additional details (collapsible) */
        '<details class="addl" style="border-top:1px solid #e2e8f0">' +
          '<summary style="padding:12px 18px;cursor:pointer;font-size:13px;font-weight:600;color:#475569">Additional Evidence-Backed Visualization</summary>' +
          '<div class="addl-mount" style="padding:14px 18px"></div>' +
        '</details>' +

        '</section>';

      /* ── populate static lists ─────────────────────────────────────── */
      var root = workspace.querySelector(".card");

      function fillList(sel, arr, empty) {
        var ul = root.querySelector(sel);
        if (!ul) return;
        var items = arr || [];
        ul.innerHTML = "";
        if (!items.length) { ul.innerHTML = "<li>" + esc(empty) + "</li>"; return; }
        items.forEach(function (t) {
          var li = document.createElement("li"); li.textContent = t; ul.appendChild(li);
        });
      }
      fillList(".est-list", spec.established_facts, "See query and evidence panel.");
      fillList(".not-list", spec.not_established, "None flagged.");
      var lims = (spec.limitations || []).filter(function (t) {
        return !/score|percent|ranking|confidence|chart are didactic/i.test(String(t));
      });
      fillList(".lim-list", lims, "None reported.");

      /* ── build evidence list in right panel ────────────────────────── */
      var evListArea = root.querySelector(".ev-list-area");
      (spec.evidence_links || []).forEach(function (e) {
        var card = document.createElement("div");
        card.className = "ev-side";
        card.setAttribute("data-eid", e.evidence_id);
        card.style.cssText = "margin-bottom:8px;padding:8px 10px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;font-size:12px";
        var cite = (e.citation || e.document_id || "").split("/").pop() || "";
        card.innerHTML =
          '<div style="font-weight:700;color:#0f766e;margin-bottom:3px">' + esc(e.evidence_id) + ' <span style="font-weight:400;color:#94a3b8">' + esc(truncate(cite, 30)) + '</span></div>' +
          '<div style="white-space:pre-wrap;color:#334155">' + esc(truncate(e.passage, 300)) + '</div>';
        evListArea.appendChild(card);
      });

      /* ── shared evidence highlight + detail ────────────────────────── */
      var evDetailArea = root.querySelector(".ev-detail-area");

      function highlightEvidence(ids) {
        var set = {};
        (ids || []).forEach(function (id) { set[id] = true; });
        evListArea.querySelectorAll("[data-eid]").forEach(function (node) {
          node.classList.toggle("evidence-hit", !!set[node.getAttribute("data-eid")]);
        });
      }

      function showEvidenceDetail(payload) {
        var eids  = payload.evidence_ids || [];
        var claim = payload.claim || "";
        var kind  = payload.kind  || "";

        var passages = eids.map(function (id) { return evidenceById[id]; }).filter(Boolean);

        var html =
          '<div style="font-size:12.5px;line-height:1.5">' +
          '<div style="font-weight:700;color:#1e293b;margin-bottom:4px">' + esc(kind) + '</div>';
        if (claim) {
          html += '<div style="margin-bottom:8px;color:#334155;font-style:italic">"' + esc(truncate(claim, 200)) + '"</div>';
        }
        if (eids.length) {
          html += '<div style="font-size:11px;color:#64748b;margin-bottom:8px">Evidence IDs: ' + esc(eids.join(", ")) + '</div>';
          passages.forEach(function (p) {
            html +=
              '<div style="margin-bottom:8px;padding:8px;border-radius:7px;background:#f0fdf4;border:1px solid #86efac">' +
              '<div style="font-weight:700;color:#0f766e;margin-bottom:3px">' + esc(p.evidence_id) + '</div>' +
              '<div style="font-size:11.5px;white-space:pre-wrap;color:#1e293b">' + esc(truncate(p.passage, 450)) + '</div>' +
              '</div>';
          });
        } else {
          html += '<div style="color:#94a3b8">No evidence IDs for this item.</div>';
        }
        html += '</div>';

        evDetailArea.innerHTML = html;
        highlightEvidence(eids);
      }

      function clearSelection() {
        evDetailArea.innerHTML = 'Select a case, outcome, or matrix cell to inspect evidence.';
        highlightEvidence([]);
      }

      /* ── primary viz mount (used by "Relationship View" tab) ──────────── */
      var primaryMount = root.querySelector(".primary-mount");
      var selectionEl  = root.querySelector(".selection");
      if (primaryMount && hasViz) {
        function showSelectionInViz(payload) {
          var item  = payload.item || {};
          var eids  = payload.evidence_ids || [];
          var label = item.event || item.label || item.location_name || item.title ||
                      (item.row && item.column ? item.row + " × " + item.column : item.relation || item.id || "");
          showEvidenceDetail({
            evidence_ids: eids,
            claim: (item.description || item.text || item.relation || ""),
            kind: "Relationship View — " + esc(label),
          });
          if (selectionEl) selectionEl.style.display = "none";
        }
        try {
          window.VizRenderers.renderPrimaryView(primaryMount, primary, evidenceById, {
            onSelect: showSelectionInViz,
            diagramLabel: pLabel,
          });
        } catch (err) {
          primaryMount.innerHTML = '<div class="error">Render error: ' + esc(err.message) + "</div>";
        }
      }

      /* ── render exploration panels ─────────────────────────────────── */
      var explorationOpts = {
        onSelect: showEvidenceDetail,
        onClear: clearSelection,
      };

      if (hasSC) {
        var scPanel = root.querySelector('.etab-panel[data-panel="sc"]');
        if (scPanel) {
          try {
            window.VizRenderers.renderSimilarCases(scPanel, as, evidenceById, explorationOpts);
          } catch (e) {
            scPanel.innerHTML = '<div class="error">' + esc(e.message) + '</div>';
          }
        }
      }
      if (hasOS) {
        var osPanel = root.querySelector('.etab-panel[data-panel="os"]');
        if (osPanel) {
          try {
            window.VizRenderers.renderOutcomeSpace(osPanel, as, evidenceById, explorationOpts);
          } catch (e) {
            osPanel.innerHTML = '<div class="error">' + esc(e.message) + '</div>';
          }
        }
      }
      if (hasFC) {
        var fcPanel = root.querySelector('.etab-panel[data-panel="fc"]');
        if (fcPanel) {
          try {
            window.VizRenderers.renderFactComparison(fcPanel, as, evidenceById, explorationOpts);
          } catch (e) {
            fcPanel.innerHTML = '<div class="error">' + esc(e.message) + '</div>';
          }
        }
      }

      /* ── additional details ─────────────────────────────────────────── */
      var addlMount = root.querySelector(".addl-mount");
      var addl      = spec.additional_details;
      if (addl && addl.type && addlMount) {
        try {
          window.VizRenderers.renderPrimaryView(addlMount, addl, evidenceById, { onSelect: showEvidenceDetail });
        } catch (e) {
          addlMount.innerHTML = '<div class="error">' + esc(e.message) + '</div>';
        }
      } else if (addlMount) {
        var addlSection = root.querySelector("details.addl");
        if (addlSection) addlSection.style.display = "none";
      }

      /* ── tab switching ──────────────────────────────────────────────── */
      root.querySelectorAll(".etab").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var target = btn.getAttribute("data-tab");
          root.querySelectorAll(".etab").forEach(function (b) {
            var active = b.getAttribute("data-tab") === target;
            b.style.cssText = tabStyle(active);
            b.classList.toggle("active", active);
          });
          root.querySelectorAll(".etab-panel").forEach(function (p) {
            p.style.display = p.getAttribute("data-panel") === target ? "" : "none";
          });
          clearSelection();
        });
      });

      if (statusEl) {
        statusEl.textContent = "Q" + qid + " · " + (spec.title || pLabel);
      }
    }

    /* ── build Q1–Q10 nav ─────────────────────────────────────────────── */
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].forEach(function (qid) {
      if (!byId[String(qid)]) return;
      var btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("data-qid", String(qid));
      btn.textContent = "Q" + qid;
      btn.addEventListener("click", function () { renderQuery(qid); });
      nav.appendChild(btn);
    });

    window.__ANSWER_VIZ_SELECT__ = function (qid) { renderQuery(qid); };
    renderQuery(1);

  } catch (err) {
    showBootError(err);
  }
})();
