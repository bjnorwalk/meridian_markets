/**
 * sw.js — REGIME v13.0 Installable Mobile PWA Service Worker
 * - Precaches core shell assets for instant startup
 * - Network-first for API requests (never serves stale prices when online)
 * - Explicitly bypasses SSE streams (/api/quotes/stream) and non-GET requests
 */

const CACHE_NAME = "regime-pwa-v13-0";
const SHELL_ASSETS = [
    "/simple",
    "/",
    "/styles.css",
    "/manifest.json",
    "/icons/regime-icon.svg",
];

self.addEventListener("install", (event) => {
    event.waitUntil(
        caches
            .open(CACHE_NAME)
            .then((cache) => cache.addAll(SHELL_ASSETS).catch(() => {}))
            .then(() => self.skipWaiting())
    );
});

self.addEventListener("activate", (event) => {
    event.waitUntil(
        caches
            .keys()
            .then((keys) =>
                Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
            )
            .then(() => self.clients.claim())
    );
});

self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.method !== "GET") return;
    const url = new URL(req.url);
    if (url.origin !== self.location.origin) return;

    // Never intercept SSE streams or health checks
    if (url.pathname.startsWith("/api/quotes/stream") || url.pathname === "/api/health") {
        return;
    }

    // Network-first for all API routes (fallback to cached copy only when offline)
    if (url.pathname.startsWith("/api/")) {
        event.respondWith(
            fetch(req)
                .then((res) => {
                    if (res && res.ok) {
                        const clone = res.clone();
                        caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
                    }
                    return res;
                })
                .catch(() => caches.match(req))
        );
        return;
    }

    // Stale-while-revalidate for static shell assets
    event.respondWith(
        fetch(req)
            .then((res) => {
                if (res && res.ok) {
                    const clone = res.clone();
                    caches.open(CACHE_NAME).then((c) => c.put(req, clone)).catch(() => {});
                }
                return res;
            })
            .catch(() => caches.match(req).then((hit) => hit || caches.match("/simple")))
    );
});
