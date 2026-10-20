/** `?debug` in the URL: log recogniser and capture diagnostics to the browser console. */
export const DEBUG = typeof window !== "undefined" && new URLSearchParams(window.location.search).has("debug");
