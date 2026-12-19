import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Served from https://ehabmahmoudramadan-crypto.github.io/fraudguard/
export default defineConfig({
  base: '/fraudguard/',
  plugins: [react()],
  build: { target: 'es2022' },
});
