document.documentElement.setAttribute("data-theme", "dark");

async function apiRequest(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(function () { return {}; });
    if (!response.ok) {
        const message = data && data.error && data.error.message ? data.error.message : "Request failed.";
        const error = new Error(message);
        error.payload = data;
        error.status = response.status;
        throw error;
    }
    return data;
}

function showNotice(element, message, kind) {
    if (!element) {
        return;
    }
    element.hidden = !message;
    element.textContent = message || "";
    element.className = "notice" + (kind ? " " + kind : "");
}

function formatElapsed(seconds) {
    const total = Number(seconds) || 0;
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return mins > 0 ? mins + "m " + secs + "s" : secs + "s";
}

function elapsedSeconds(record) {
    const start = Date.parse((record && record.start_time) || "");
    if (!Number.isNaN(start)) {
        const running = record.status === "queued" || record.status === "running" || record.status === "cancelling";
        const end = running || !record.completion_time ? Date.now() : Date.parse(record.completion_time);
        if (!Number.isNaN(end)) {
            return Math.max(0, Math.floor((end - start) / 1000));
        }
    }
    return Number(record && record.elapsed_seconds) || 0;
}
