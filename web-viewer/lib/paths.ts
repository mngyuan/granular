import path from "node:path";

export const REPO_ROOT = path.resolve(process.cwd(), "..");
export const WORK_ROOT = path.join(REPO_ROOT, "work");

export function resolveFrame(rel: string): string | null {
  const abs = path.resolve(REPO_ROOT, rel);
  const prefix = WORK_ROOT + path.sep;
  if (!abs.startsWith(prefix)) return null;
  return abs;
}
