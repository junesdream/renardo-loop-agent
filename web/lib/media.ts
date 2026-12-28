import fs from "node:fs";
import path from "node:path";

/**
 * True if a non-empty file exists in public/. Checked at build time (and on each
 * request in `next dev`), so a missing file shows a placeholder, not a broken player.
 */
export function publicFileExists(src: string): boolean {
  try {
    const stat = fs.statSync(path.join(process.cwd(), "public", src));
    return stat.isFile() && stat.size > 0;
  } catch {
    return false;
  }
}
