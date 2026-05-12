import fs from "node:fs/promises";
import path from "node:path";
import { WORK_ROOT } from "@/lib/paths";

export async function GET() {
  let entries: import("node:fs").Dirent[];
  try {
    entries = await fs.readdir(WORK_ROOT, { withFileTypes: true });
  } catch {
    return Response.json({ works: [] });
  }
  const works: { id: string }[] = [];
  for (const e of entries) {
    if (!e.isDirectory()) continue;
    try {
      await fs.access(path.join(WORK_ROOT, e.name, "analysis.json"));
      works.push({ id: e.name });
    } catch {
      // skip dirs without analysis.json
    }
  }
  works.sort((a, b) => a.id.localeCompare(b.id));
  return Response.json({ works });
}
