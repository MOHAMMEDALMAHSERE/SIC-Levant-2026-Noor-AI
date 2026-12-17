import { defineConfig, mergeConfig } from 'vite'
import base from './vite.config'

// Isolated output; never copy public/ or load local environment files for sharing.
export default defineConfig(mergeConfig(base, {
  envDir: false,
  envPrefix: 'NOOR_DEMO_PUBLIC_',
  publicDir: false,
  define: { 'import.meta.env.VITE_API_BASE_URL': JSON.stringify('') },
  build: { outDir: 'dist-demo', sourcemap: false },
}))
