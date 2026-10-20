// Copies the sign assets (signs/gifs, signs/letters) into apps/web/public/signs so Next serves them.
// signs/ stays the single source; the copy is git-ignored. Skips files whose size already matches.
import { cpSync, existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "signs");
const dst = join(root, "apps", "web", "public", "signs");
let copied = 0;
for (const sub of ["gifs", "letters"]) {
  mkdirSync(join(dst, sub), { recursive: true });
  for (const f of readdirSync(join(src, sub))) {
    const a = join(src, sub, f), b = join(dst, sub, f);
    if (existsSync(b) && statSync(b).size === statSync(a).size) continue;
    cpSync(a, b);
    copied++;
  }
}
console.log(`assets:sync: ${copied} file(s) copied to apps/web/public/signs`);
