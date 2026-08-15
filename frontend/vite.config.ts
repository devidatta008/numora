import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(import.meta.dirname, './src'),
      '@shared': path.resolve(import.meta.dirname, '../shared'),
      '@concepts': path.resolve(import.meta.dirname, '../concept-library'),
    },
  },
  server: {
    fs: {
      // Allow serving files from the project root (for concept-library and shared)
      allow: [path.resolve(import.meta.dirname, '..')],
    },
  },
})
