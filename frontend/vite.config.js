import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));

export default defineConfig(({ mode }) => {
  // Load shared configuration from the single root .env file
  const rootEnv = loadEnv(mode, repoRoot, "");
  const frontendPort = Number(rootEnv.FRONTEND_PORT || 5173);
  const backendPort = Number(rootEnv.BACKEND_PORT || 8001);
  const backendTarget =
    process.env.VITE_BACKEND_URL ||
    rootEnv.VITE_BACKEND_URL ||
    `http://127.0.0.1:${backendPort}`;

  const apiProxyConfig = {
    "/api": {
      target: backendTarget,
      changeOrigin: true,
      rewrite: (path) => path.replace(/^\/api/, ""),
    },
  };

  return {
    envDir: resolve(repoRoot),
    plugins: [react(), tailwindcss()],
    server: {
      port: Number.isFinite(frontendPort) ? frontendPort : 5173,
      proxy: apiProxyConfig,
    },
    preview: {
      port: 4173,
      proxy: apiProxyConfig,
    },
  };
});

