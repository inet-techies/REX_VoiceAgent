import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Proxy /api requests during local dev/preview to the FastAPI backend (default port 8001)
const backendTarget = process.env.VITE_BACKEND_URL || "http://127.0.0.1:8001";
const apiProxyConfig = {
  "/api": {
    target: backendTarget,
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api/, ""),
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: apiProxyConfig,
  },
  preview: {
    port: 4173,
    proxy: apiProxyConfig,
  },
});

