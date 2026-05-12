import fs from "node:fs/promises";
import path from "node:path";
import { WORK_ROOT } from "@/lib/paths";

export async function GET(_req: Request, ctx: RouteContext<"/api/works/[id]">) {
  const { id } = await ctx.params;
  if (id.includes("/") || id.includes("\\") || id.includes("..") || id.startsWith(".")) {
    return new Response("bad id", { status: 400 });
  }
  const file = path.join(WORK_ROOT, id, "analysis.json");
  try {
    const data = await fs.readFile(file, "utf-8");
    return new Response(data, {
      headers: { "Content-Type": "application/json" },
    });
  } catch {
    return new Response("not found", { status: 404 });
  }
}
