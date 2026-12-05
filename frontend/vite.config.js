import { defineConfig } from "vite";

// Geliştirme: `npm run dev` → http://localhost:5173, /api istekleri FastAPI'ye (8000) gider.
// Demo: `npm run build` → dist/, FastAPI aynı porttan sunar (backend/server.py).
export default defineConfig({
  server: {
    host: true, // aynı ağdaki telefondan erişim
    port: 5173,
    proxy: { "/api": "http://localhost:8000" },
  },
  build: { chunkSizeWarningLimit: 1500 },
});
