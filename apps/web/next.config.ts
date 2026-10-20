import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  // Dev only: forward browser errors to the terminal, but not MediaPipe's info/warning chatter
  // ("OpenGL error checking is disabled", "Feedback manager…", "NORM_RECT…"). The browser console still has everything.
  logging: { browserToTerminal: "error" },
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
