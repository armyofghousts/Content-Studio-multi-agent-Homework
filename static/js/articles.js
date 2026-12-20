(function () {
    const listElement = document.getElementById("article-list");
    const libraryMessage = document.getElementById("library-message");
    const detailTitle = document.getElementById("article-title");

    function escapeHtml(value) {
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;");
    }

    function isCitationLabel(value) {
        return /^\[?S\d+\]?$/.test(String(value || "").trim());
    }

    function hideInlineCitations(root) {
        Array.prototype.forEach.call(root.querySelectorAll("a"), function (link) {
            if (isCitationLabel(link.textContent)) {
                link.remove();
            }
        });
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        const nodes = [];
        while (walker.nextNode()) {
            nodes.push(walker.currentNode);
        }
        nodes.forEach(function (node) {
            node.nodeValue = String(node.nodeValue || "")
                .replace(/\s*\[S\d+\](?:\([^)]+\))?/g, "")
                .replace(/\s+([.,;:!?])/g, "$1");
        });
    }

    function removeSourcesSections(root) {
        Array.prototype.slice.call(root.querySelectorAll("h2")).forEach(function (heading) {
            if ((heading.textContent || "").trim().toLowerCase() !== "sources") {
                return;
            }
            let node = heading.nextSibling;
            heading.remove();
            while (node) {
                const next = node.nextSibling;
                if (node.nodeType === 1 && /^H[1-2]$/.test(node.tagName)) {
                    break;
                }
                node.parentNode.removeChild(node);
                node = next;
            }
        });
    }

    function appendSourcesSection(root, sources) {
        if (!sources || !sources.length) {
            return;
        }
        const heading = document.createElement("h2");
        heading.textContent = "Sources";
        const list = document.createElement("ul");
        sources.forEach(function (source) {
            const item = document.createElement("li");
            const label = document.createElement("strong");
            label.textContent = source.source_id || "";
            item.appendChild(label);
            item.appendChild(document.createTextNode(" " + (source.title || "") + " — "));
            if (source.url) {
                const link = document.createElement("a");
                link.href = source.url;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.textContent = source.url;
                item.appendChild(link);
            }
            list.appendChild(item);
        });
        root.appendChild(heading);
        root.appendChild(list);
    }

    function renderArticleView(html, sources) {
        const root = document.createElement("div");
        root.innerHTML = html || "";
        hideInlineCitations(root);
        if (sources && sources.length) {
            removeSourcesSections(root);
            appendSourcesSection(root, sources);
        }
        return root.innerHTML;
    }

    function showTab(tabName) {
        const articleTab = document.getElementById("article-tab");
        const technicalTab = document.getElementById("technical-tab");
        const articleButton = document.getElementById("tab-article");
        const technicalButton = document.getElementById("tab-technical");
        if (!articleTab || !technicalTab) {
            return;
        }
        const showTechnical = tabName === "technical";
        articleTab.hidden = showTechnical;
        technicalTab.hidden = !showTechnical;
        if (articleButton) {
            articleButton.classList.toggle("active", !showTechnical);
        }
        if (technicalButton) {
            technicalButton.classList.toggle("active", showTechnical);
        }
    }

    async function loadLibrary() {
        if (!listElement) {
            return;
        }
        try {
            const data = await apiRequest("/api/articles");
            const articles = data.articles || [];
            if (!articles.length) {
                listElement.innerHTML = '<p class="muted">No verified articles yet.</p>';
                return;
            }
            listElement.innerHTML = articles.map(function (article) {
                const trace = article.langsmith_trace_url
                    ? '<a class="btn btn-ghost" href="' + escapeHtml(article.langsmith_trace_url) + '" target="_blank" rel="noopener noreferrer">Open LangSmith Trace</a>'
                    : "";
                return (
                    '<article class="article-item">' +
                        "<h2>" + escapeHtml(article.title || "Untitled") + "</h2>" +
                        "<p>Topic: " + escapeHtml(article.topic || "") + "</p>" +
                        "<p>Language: " + escapeHtml(article.language || "") +
                        " · Word count: " + escapeHtml(article.word_count || 0) +
                        " · Created: " + escapeHtml(article.creation_date || "") +
                        " · Status: " + escapeHtml(article.approval_status || "") + "</p>" +
                        '<div class="article-actions">' +
                            '<a class="btn btn-primary" href="/articles/' + encodeURIComponent(article.article_id) + '">Open article</a>' +
                            '<a class="btn btn-ghost" href="/api/articles/' + encodeURIComponent(article.article_id) + '/download">Download Markdown</a>' +
                            trace +
                            '<button class="btn btn-danger" type="button" data-delete="' + escapeHtml(article.article_id) + '">Delete</button>' +
                        "</div>" +
                    "</article>"
                );
            }).join("");
        } catch (error) {
            showNotice(libraryMessage, error.message, "error");
        }
    }

    async function loadDetail() {
        if (!detailTitle || !window.ARTICLE_ID) {
            return;
        }
        const message = document.getElementById("detail-message");
        try {
            const data = await apiRequest("/api/articles/" + window.ARTICLE_ID);
            const metadata = data.metadata || {};
            const seo = metadata.seo || {};
            detailTitle.textContent = metadata.title || "Untitled article";
            document.getElementById("article-meta").textContent =
                (metadata.topic || "") + " · " + (metadata.approval_status || "");
            document.getElementById("article-body").innerHTML = renderArticleView(data.html || "", data.sources || []);
            document.getElementById("detail-actions").hidden = false;
            document.getElementById("detail-tabs").hidden = false;
            showTab("article");
            document.getElementById("seo-title").textContent = seo.seo_title || "";
            document.getElementById("seo-description").textContent = seo.meta_description || "";
            document.getElementById("seo-slug").textContent = seo.slug || "";
            document.getElementById("seo-keywords").textContent = (seo.keywords || []).join(", ");
            document.getElementById("seo-tags").textContent = (seo.tags || []).join(", ");
            document.getElementById("word-count").textContent = metadata.actual_word_count || 0;
            document.getElementById("creation-date").textContent = metadata.creation_date || "";
            document.getElementById("approval-status").textContent = metadata.approval_status || "";
            document.getElementById("download-btn").href = "/api/articles/" + window.ARTICLE_ID + "/download";

            const traceBtn = document.getElementById("trace-btn");
            const traceRow = document.getElementById("trace-row");
            if (metadata.langsmith_trace_url) {
                traceRow.hidden = false;
                traceBtn.href = metadata.langsmith_trace_url;
            } else if (traceRow) {
                traceRow.hidden = true;
            }

            const review = data.review || {};
            const finalResult = review.final_verification_result || {};
            const claims = finalResult.claims || [];
            const supported = claims.filter(function (claim) { return claim.status === "supported"; }).length;
            const unsupported = claims.filter(function (claim) { return claim.status === "unsupported"; }).length;
            const contradicted = claims.filter(function (claim) { return claim.status === "contradicted"; }).length;
            const summary = document.getElementById("factcheck-summary");
            summary.innerHTML =
                "<li><strong>Final verification status:</strong> " + (finalResult.passed ? "Passed" : "Failed") + "</li>" +
                "<li><strong>Supported claims:</strong> " + supported + "</li>" +
                "<li><strong>Unsupported claims:</strong> " + unsupported + "</li>" +
                "<li><strong>Contradicted claims:</strong> " + contradicted + "</li>" +
                "<li><strong>Revision cycles:</strong> " + (review.revision_count || 0) + "</li>";
            document.getElementById("factcheck-details").textContent = JSON.stringify(claims, null, 2);

            const verified = metadata.verified !== false;
            document.getElementById("approve-btn").disabled = !verified || metadata.approval_status === "Published";
            document.getElementById("reject-btn").disabled = !verified || metadata.approval_status === "Rejected";
        } catch (error) {
            showNotice(message, error.message, "error");
        }
    }

    document.addEventListener("click", async function (event) {
        const deleteId = event.target && event.target.getAttribute("data-delete");
        if (deleteId) {
            if (!window.confirm("Delete this article? This cannot be undone.")) {
                return;
            }
            try {
                await apiRequest("/api/articles/" + deleteId, { method: "DELETE" });
                loadLibrary();
            } catch (error) {
                showNotice(libraryMessage, error.message, "error");
            }
        }
    });

    const detailTabs = document.getElementById("detail-tabs");
    if (detailTabs) {
        detailTabs.addEventListener("click", function (event) {
            const tabName = event.target && event.target.getAttribute("data-tab");
            if (tabName) {
                showTab(tabName);
            }
        });
    }

    const approveBtn = document.getElementById("approve-btn");
    const rejectBtn = document.getElementById("reject-btn");
    const deleteBtn = document.getElementById("delete-btn");

    if (approveBtn) {
        approveBtn.addEventListener("click", async function () {
            try {
                await apiRequest("/api/articles/" + window.ARTICLE_ID + "/approve", { method: "POST" });
                loadDetail();
            } catch (error) {
                showNotice(document.getElementById("detail-message"), error.message, "error");
            }
        });
    }
    if (rejectBtn) {
        rejectBtn.addEventListener("click", async function () {
            try {
                await apiRequest("/api/articles/" + window.ARTICLE_ID + "/reject", { method: "POST" });
                loadDetail();
            } catch (error) {
                showNotice(document.getElementById("detail-message"), error.message, "error");
            }
        });
    }
    if (deleteBtn) {
        deleteBtn.addEventListener("click", async function () {
            if (!window.confirm("Delete this article? This cannot be undone.")) {
                return;
            }
            try {
                await apiRequest("/api/articles/" + window.ARTICLE_ID, { method: "DELETE" });
                window.location.href = "/articles";
            } catch (error) {
                showNotice(document.getElementById("detail-message"), error.message, "error");
            }
        });
    }

    loadLibrary();
    loadDetail();
})();
