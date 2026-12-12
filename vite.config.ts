import { defineConfig } from 'vite';

export default defineConfig({
  assetsInclude: ['**/*.glb', '**/*.gltf'],
  server: {
    port: 5173,
    open: false,
  },
});
