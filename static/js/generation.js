(function () {
    const AGENTS = [
        { id: "researcher", label: "Researcher" },
        { id: "outliner", label: "Outliner" },
        { id: "writer", label: "Writer" },
        { id: "fact_checker", label: "Fact-checker" },
        { id: "editor", label: "Editor" },
        { id: "seo", label: "SEO" }
    ];

    const form = document.getElementById("generation-form");
    const generateBtn = document.getElementById("generate-btn");
    const cancelBtn = document.getElementById("cancel-btn");
    const formMessage = document.getElementById("form-message");
    const progressPanel = document.getElementById("progress-panel");
    const agentList = document.getElementById("agent-list");
    let pollTimer = null;
    let currentGenerationId = null;

    function validateForm() {
        const topic = document.getElementById("topic").value.trim();
        const topicError = document.getElementById("topic-error");
        topicError.textContent = "";
        if (topic.length < 3) {
            topicError.textContent = "Topic must contain at least 3 characters.";
            return null;
        }
        return {
            topic: topic,
            language: document.getElementById("language").value,
            word_count: Number(document.getElementById("word_count").value),
            audience: document.getElementById("audience").value,
            style: document.getElementById("style").value
        };
    }

    function agentStatus(agentId, record) {
        const completed = record.completed_agents || [];
        const current = record.current_agent;
        if (record.failed_agent === agentId || (record.status === "failed" && current === agentId)) {
            return "failed";
        }
        if (completed.indexOf(agentId) !== -1 && current !== agentId) {
            return "completed";
        }
        if (current === agentId || (agentId === "fact_checker" && current === "final_fact_checker")) {
            return "active";
        }
        return "waiting";
    }

    function factCheckSummary(output) {
        if (!output || typeof output !== "object") {
            return "";
        }
        const stats = output.verification_stats || {};
        const claims = output.claims || [];
        const failed = claims.filter(function (claim) {
            return claim.status && claim.status !== "supported";
        });
        const items = output.revision_items || [];
        let html = '<div class="fact-check-summary">';
        if (stats.supported_claims !== undefined) {
            html += "<p>Supported claims: " + escapeHtml(stats.supported_claims) +
                " · Unsupported claims: " + escapeHtml(stats.unsupported_claims || 0) +
                " · Contradicted claims: " + escapeHtml(stats.contradicted_claims || 0) +
                " · Modified sections: " + escapeHtml(stats.modified_sections || 0) +
                " · Reused verification results: " + escapeHtml(stats.reused_results || 0) +
                " · Duration: " + escapeHtml(stats.verification_duration_seconds || 0) + "s</p>";
        }
        if (failed.length || items.length) {
            html += "<p>Failed claims</p><ul>";
            const rows = items.length ? items : failed;
            rows.forEach(function (item) {
                html += "<li><strong>" + escapeHtml(item.section_id || item.section || "section") +
                    "</strong>: " + escapeHtml(item.claim || "") +
                    " (" + escapeHtml(item.status || "failed") + "). " +
                    escapeHtml(item.reason || item.explanation || "") +
                    (item.suggested_correction ? " Suggested correction: " + escapeHtml(item.suggested_correction) : "") +
                    "</li>";
            });
            html += "</ul>";
        } else if (output.passed === false && (output.issues || []).length) {
            html += "<p>Failed claims</p><ul>";
            (output.issues || []).forEach(function (issue) {
                html += "<li>" + escapeHtml(issue) + "</li>";
            });
            html += "</ul>";
        }
        html += "</div>";
        return html;
    }

    function renderAgents(record) {
        const outputs = record.agent_outputs || {};
        agentList.innerHTML = AGENTS.map(function (agent) {
            const status = agentStatus(agent.id, record);
            const output = outputs[agent.id] ||
                (agent.id === "fact_checker" ? (outputs.final_fact_checker || record.fact_check_results) : null);
            const body = output ? JSON.stringify(output, null, 2) : "No output yet.";
            const summary = agent.id === "fact_checker" ? factCheckSummary(output) : "";
            return (
                '<details class="agent-card">' +
                    "<summary><span>" + agent.label + '</span><span class="status-' + status + '">' + status + "</span></summary>" +
                    summary +
                    "<pre>" + escapeHtml(body) + "</pre>" +
                "</details>"
            );
        }).join("");
    }

    function escapeHtml(value) {
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;");
    }

    function renderRecord(record) {
        progressPanel.hidden = false;
        currentGenerationId = record.generation_id;
        document.getElementById("status-pill").textContent = record.status;
        document.getElementById("current-agent").textContent = record.current_agent || "—";
        document.getElementById("elapsed-time").textContent = formatElapsed(elapsedSeconds(record));
        document.getElementById("revision-count").textContent = record.revision_count || 0;
        document.getElementById("max-revisions").textContent = record.max_revisions || 3;
        document.getElementById("generation-id").textContent = record.generation_id;
        document.getElementById("progress-fill").style.width = (record.progress || 0) + "%";
        document.getElementById("progress-label").textContent = (record.progress || 0) + "%";
        renderAgents(record);

        const logList = document.getElementById("log-list");
        logList.innerHTML = (record.logs || []).map(function (entry) {
            return "<li>[" + escapeHtml(entry.timestamp || "") + "] " +
                escapeHtml(entry.agent || "") + ": " + escapeHtml(entry.message || "") + "</li>";
        }).join("");

        const warning = document.getElementById("trace-warning");
        showNotice(warning, record.tracing_warning || "", "warning");

        const errorBox = document.getElementById("error-box");
        const successBox = document.getElementById("success-box");
        if (record.status === "failed") {
            const error = record.error_information || {};
            showNotice(
                errorBox,
                "Generation failed" +
                    (record.failed_agent ? " in " + record.failed_agent : "") +
                    ". " + (error.message || "Unknown error.") +
                    " Generation ID: " + record.generation_id,
                "error"
            );
        } else {
            showNotice(errorBox, "", "");
        }

        if (record.status === "completed" && record.article_id) {
            successBox.hidden = false;
            successBox.className = "notice success";
            successBox.innerHTML = 'Article generated and pending approval. <a href="/articles/' +
                encodeURIComponent(record.article_id) + '">Open article</a>';
        } else if (record.status === "cancelled") {
            showNotice(successBox, "Generation cancelled.", "warning");
        } else {
            showNotice(successBox, "", "");
        }

        const running = record.status === "queued" || record.status === "running" || record.status === "cancelling";
        generateBtn.disabled = running;
        cancelBtn.hidden = !running;
        cancelBtn.disabled = record.status === "cancelling";
        cancelBtn.textContent = record.status === "cancelling" ? "Cancelling…" : "Cancel Generation";
    }

    async function pollGeneration(generationId) {
        try {
            const record = await apiRequest("/api/generations/" + generationId);
            renderRecord(record);
            if (record.status === "queued" || record.status === "running" || record.status === "cancelling") {
                pollTimer = window.setTimeout(function () { pollGeneration(generationId); }, 1500);
            }
        } catch (error) {
            showNotice(formMessage, error.message, "error");
        }
    }

    async function restoreActiveGeneration() {
        try {
            const data = await apiRequest("/api/generations/active");
            if (data.active && data.generation) {
                renderRecord(data.generation);
                pollGeneration(data.generation.generation_id);
            }
        } catch (error) {
            showNotice(formMessage, error.message, "error");
        }
    }

    form.addEventListener("submit", async function (event) {
        event.preventDefault();
        const payload = validateForm();
        if (!payload) {
            return;
        }
        showNotice(formMessage, "", "");
        try {
            const record = await apiRequest("/api/generations", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            renderRecord(record);
            pollGeneration(record.generation_id);
        } catch (error) {
            showNotice(formMessage, error.message, "error");
        }
    });

    cancelBtn.addEventListener("click", async function () {
        if (!currentGenerationId) {
            return;
        }
        try {
            const record = await apiRequest("/api/generations/" + currentGenerationId + "/cancel", {
                method: "POST"
            });
            renderRecord(record);
            pollGeneration(currentGenerationId);
        } catch (error) {
            showNotice(formMessage, error.message, "error");
        }
    });

    restoreActiveGeneration();
})();
