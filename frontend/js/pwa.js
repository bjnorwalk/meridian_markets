/**
 * pwa.js — Registers the REGIME v13.0 Service Worker & optional install prompt handler.
 */

let deferredInstallPrompt = null;

export function initPwa() {
    if (typeof window === "undefined") return;

    if ("serviceWorker" in navigator && (window.location.protocol === "https:" || window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost")) {
        window.addEventListener("load", () => {
            navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {
                // Silent graceful degradation if SW disabled
            });
        });
    }

    window.addEventListener("beforeinstallprompt", (ev) => {
        ev.preventDefault();
        deferredInstallPrompt = ev;
        const btn = document.getElementById("pwa-install-btn");
        if (btn) btn.classList.remove("hidden");
    });

    const installBtn = document.getElementById("pwa-install-btn");
    installBtn?.addEventListener("click", async () => {
        if (!deferredInstallPrompt) return;
        deferredInstallPrompt.prompt();
        try {
            await deferredInstallPrompt.userChoice;
        } catch {
            // ignore
        }
        deferredInstallPrompt = null;
        installBtn.classList.add("hidden");
    });
}
