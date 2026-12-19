/// <reference types="vitest/config" />
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import versionsPlugin from './vite-plugin-versions.ts'

// https://vite.dev/config/
export default defineConfig({
  // Served from https://georg-wuitschik-Roche.github.io/zScore-App/
  base: '/zScore-App/',
  plugins: [
    react(),
    versionsPlugin(),
    {
      // Pages serves static files. Put the policy before any scripts or assets.
      name: 'zscore-content-security-policy',
      apply: 'build',
      transformIndexHtml() {
        return [{
          tag: 'meta',
          injectTo: 'head-prepend',
          attrs: {
            'http-equiv': 'Content-Security-Policy',
            content: [
              "default-src 'none'",
              "base-uri 'none'",
              "form-action 'none'",
              "script-src 'self' 'wasm-unsafe-eval'",
              "worker-src 'self' blob:",
              "style-src 'self' 'unsafe-inline'",
              "font-src data:",
              "img-src 'self' blob: data:",
              "connect-src 'self' https://ahlbrecht.io/zscore/collect",
            ].join('; '),
          },
        }]
      },
    },
  ],
  build: {
    // Ship all font subsets in the same CSS. No additional font requests
    // should depend on the characters present in a local file.
    assetsInlineLimit: (path) => path.endsWith('.woff2') ? true : undefined,
    license: { fileName: 'licenses.md' },
  },
  define: {
    'import.meta.env.VITE_RELEASE': JSON.stringify(process.env.GITHUB_SHA?.slice(0, 12) ?? 'local'),
  },
  resolve: {
    alias: {
      // Use pre-built browser bundle to avoid Node.js builtin imports
      'plotly.js': 'plotly.js-dist-min',
    },
  },
  optimizeDeps: {
    // Force Vite to pre-bundle Plotly (5MB) instead of transforming on every request
    include: ['plotly.js-dist-min', 'react-plotly.js/factory'],
  },
  test: {
    globals: true,
    environment: 'node',
    include: ['src/__tests__/**/*.test.ts'],
  },
})
