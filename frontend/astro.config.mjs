// @ts-check
import { defineConfig } from 'astro/config';

import react from '@astrojs/react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  server: { host: true, port: 4321 },
  integrations: [react()],

  vite: {
    plugins: [tailwindcss()],
    server: {
      // The browser calls /api on this same origin and the dev server forwards
      // it to Flask, so phones on the LAN only need to reach this port.
      proxy: { '/api': 'http://127.0.0.1:5000' },
    },
  },
});
