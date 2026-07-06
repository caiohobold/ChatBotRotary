import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Redireciona chamadas /api/* para o backend FastAPI em localhost:8000
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/chat': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/info': 'http://localhost:8000',
    },
  },
})
