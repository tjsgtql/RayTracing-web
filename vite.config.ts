import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  assetsInclude: ['**/*.glb', '**/*.gltf'],
  server: {
    port: 5173,
    open: false,
  },
});
