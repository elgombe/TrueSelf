// @ts-check
// `npm run dev:phone`: the normal dev config served over HTTPS with a
// self-signed certificate. Phone browsers only allow camera access on HTTPS.
import basicSsl from '@vitejs/plugin-basic-ssl';
import { mergeConfig } from 'astro/config';

import base from './astro.config.mjs';

export default mergeConfig(base, {
  vite: {
    plugins: [basicSsl({ name: 'trueself-dev' })],
    // No hot reload: when the phone backgrounds the tab (e.g. to open the
    // camera app) the HMR socket drops and Vite reloads the page on
    // reconnect, wiping the customer's progress. Refresh manually instead.
    server: { hmr: false },
  },
});
