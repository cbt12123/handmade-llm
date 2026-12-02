import { defineConfig } from 'astro/config';
import { prepare } from './src/lib/course.mjs';
prepare();
export default defineConfig({ output: 'static', trailingSlash: 'always', devToolbar: { enabled: false } });
