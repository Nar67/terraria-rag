/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev`: this app on :5173, /v1 proxied to the API (RAG_API_URL,
// default http://127.0.0.1:8000). `npm run build`: web/dist, which the API
// serves at / (api.py).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/v1': process.env.RAG_API_URL ?? 'http://127.0.0.1:8000' },
  },
  test: { environment: 'node' },
})
