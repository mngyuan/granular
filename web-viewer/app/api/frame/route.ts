import fs from "node:fs/promises";
import { NextRequest } from "next/server";
import { resolveFrame } from "@/lib/paths";

export async function GET(req: NextRequest) {
  const rel = req.nextUrl.searchParams.get("path");
  if (!rel) return new Response("missing path", { status: 400 });
  const abs = resolveFrame(rel);
  if (!abs) return new Response("forbidden", { status: 403 });
  try {
    const data = await fs.readFile(abs);
    return new Response(new Uint8Array(data), {
      headers: {
        "Content-Type": "image/jpeg",
        "Cache-Control": "public, max-age=3600",
      },
    });
  } catch {
    return new Response("not found", { status: 404 });
  }
}
