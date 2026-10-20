import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: { "@": fileURLToPath(new URL("./apps/web", import.meta.url)) },
  },
  test: {
    include: ["packages/*/test/**/*.test.ts", "apps/web/lib/**/*.test.ts", "ml/extract/test/**/*.test.ts"],
  },
});
