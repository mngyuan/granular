"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Analysis, Clip, Frame } from "@/lib/types";

function frameUrl(path: string) {
  return `/api/frame?path=${encodeURIComponent(path)}`;
}

function midpointFrame(clip: Clip): Frame | null {
  if (!clip.frames.length) return null;
  const mid = (clip.start_s + clip.end_s) / 2;
  let best = clip.frames[0];
  let bestD = Math.abs(best.sample.timestamp_s - mid);
  for (let i = 1; i < clip.frames.length; i++) {
    const f = clip.frames[i];
    const d = Math.abs(f.sample.timestamp_s - mid);
    if (d < bestD) {
      best = f;
      bestD = d;
    }
  }
  return best;
}

function rgbCss(c: [number, number, number]) {
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}

function fmtTime(s: number) {
  const m = Math.floor(s / 60);
  const ss = s - m * 60;
  return `${m}:${ss.toFixed(2).padStart(5, "0")}`;
}

function topTags(tags: Record<string, number>, perCategory = 1) {
  const byCat: Record<string, [string, number][]> = {};
  for (const [k, v] of Object.entries(tags)) {
    const idx = k.indexOf(":");
    const cat = idx >= 0 ? k.slice(0, idx) : "";
    const label = idx >= 0 ? k.slice(idx + 1) : k;
    (byCat[cat] ||= []).push([label, v]);
  }
  return Object.entries(byCat).map(([cat, arr]) => {
    arr.sort((a, b) => b[1] - a[1]);
    return { category: cat, items: arr.slice(0, perCategory) };
  });
}

const BBOX_COLORS = [
  "#f43f5e",
  "#22d3ee",
  "#a3e635",
  "#fb923c",
  "#c084fc",
  "#facc15",
];

function colorForLabel(label: string) {
  let h = 0;
  for (let i = 0; i < label.length; i++) h = (h * 31 + label.charCodeAt(i)) >>> 0;
  return BBOX_COLORS[h % BBOX_COLORS.length];
}

export default function Viewer() {
  const [works, setWorks] = useState<{ id: string }[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [active, setActive] = useState<{ clipIdx: number; frame: Frame } | null>(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);

  useEffect(() => {
    fetch("/api/works")
      .then((r) => r.json())
      .then((d: { works: { id: string }[] }) => {
        setWorks(d.works);
        if (d.works.length) setSelectedId((s) => s ?? d.works[0].id);
      });
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setLoadingAnalysis(true);
    setAnalysis(null);
    setActive(null);
    fetch(`/api/works/${encodeURIComponent(selectedId)}`)
      .then((r) => r.json())
      .then((d: Analysis) => setAnalysis(d))
      .finally(() => setLoadingAnalysis(false));
  }, [selectedId]);

  const reps = useMemo(() => {
    if (!analysis) return [] as { clip: Clip; frame: Frame }[];
    const out: { clip: Clip; frame: Frame }[] = [];
    for (const c of analysis.clips) {
      const f = midpointFrame(c);
      if (f) out.push({ clip: c, frame: f });
    }
    return out;
  }, [analysis]);

  // Set initial active to first rep when analysis loads
  useEffect(() => {
    if (reps.length && !active) {
      setActive({ clipIdx: reps[0].clip.index, frame: reps[0].frame });
    }
  }, [reps, active]);

  const aspect = analysis
    ? analysis.metadata.width / analysis.metadata.height
    : 16 / 9;

  return (
    <div className="flex flex-col h-screen text-zinc-100 bg-zinc-950">
      {/* Top bar */}
      <header className="flex items-center gap-3 px-4 py-2 border-b border-zinc-800 shrink-0">
        <span className="text-sm font-semibold text-zinc-300">granular viewer</span>
        <select
          className="bg-zinc-900 border border-zinc-700 text-sm rounded px-2 py-1 max-w-[60ch]"
          value={selectedId ?? ""}
          onChange={(e) => setSelectedId(e.target.value)}
        >
          {works.length === 0 && <option value="">(no analyses found)</option>}
          {works.map((w) => (
            <option key={w.id} value={w.id}>
              {w.id}
            </option>
          ))}
        </select>
        {analysis && (
          <span className="text-xs text-zinc-500 ml-auto">
            {analysis.clips.length} clips · {fmtTime(analysis.metadata.duration_s)} ·{" "}
            {analysis.metadata.width}×{analysis.metadata.height} · {analysis.metadata.fps}fps
          </span>
        )}
      </header>

      {/* Main area */}
      <div className="flex flex-1 min-h-0">
        {/* Theatre */}
        <div className="flex-1 min-w-0 flex items-center justify-center bg-black p-4">
          {loadingAnalysis && <div className="text-zinc-500 text-sm">loading…</div>}
          {!loadingAnalysis && active && (
            <Theatre frame={active.frame} aspect={aspect} />
          )}
          {!loadingAnalysis && !active && (
            <div className="text-zinc-500 text-sm">hover a thumbnail below</div>
          )}
        </div>

        {/* Info panel */}
        <aside className="w-80 shrink-0 border-l border-zinc-800 overflow-y-auto">
          {active && analysis && (
            <InfoPanel
              frame={active.frame}
              clip={analysis.clips[active.clipIdx]}
              videoColors={analysis.dominant_colors}
              avgShot={analysis.avg_shot_length_s}
            />
          )}
        </aside>
      </div>

      {/* Filmstrip */}
      <div className="shrink-0 border-t border-zinc-800 bg-zinc-950">
        <div className="flex gap-2 overflow-x-auto px-3 py-3">
          {reps.map(({ clip, frame }) => {
            const isActive = active?.clipIdx === clip.index;
            return (
              <button
                key={clip.index}
                onMouseEnter={() => setActive({ clipIdx: clip.index, frame })}
                onFocus={() => setActive({ clipIdx: clip.index, frame })}
                className={`relative shrink-0 rounded overflow-hidden border ${
                  isActive ? "border-sky-400" : "border-zinc-800"
                } hover:border-sky-400 focus:outline-none focus:border-sky-400`}
                style={{ width: 140, aspectRatio: aspect }}
                title={`clip ${clip.index} · ${fmtTime(clip.start_s)}–${fmtTime(clip.end_s)}`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={frameUrl(frame.sample.path)}
                  alt={`clip ${clip.index}`}
                  loading="lazy"
                  className="w-full h-full object-cover"
                />
                <span className="absolute bottom-0 left-0 right-0 text-[10px] px-1 py-0.5 bg-black/70 text-zinc-200 flex justify-between">
                  <span>#{clip.index}</span>
                  <span>{(clip.end_s - clip.start_s).toFixed(2)}s</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function Theatre({ frame, aspect }: { frame: Frame; aspect: number }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  return (
    <div
      ref={wrapRef}
      className="relative bg-black"
      style={{
        aspectRatio: aspect,
        maxHeight: "100%",
        maxWidth: "100%",
        width: "100%",
      }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={frameUrl(frame.sample.path)}
        alt={frame.caption ?? "frame"}
        className="absolute inset-0 w-full h-full object-contain"
      />
      <div className="absolute inset-0 pointer-events-none">
        {frame.objects.map((o, i) => {
          const [x1, y1, x2, y2] = o.bbox;
          const color = colorForLabel(o.label);
          return (
            <div
              key={i}
              className="absolute border-2 rounded-sm"
              style={{
                left: `${x1 * 100}%`,
                top: `${y1 * 100}%`,
                width: `${(x2 - x1) * 100}%`,
                height: `${(y2 - y1) * 100}%`,
                borderColor: color,
              }}
            >
              <span
                className="absolute -top-5 left-0 text-[11px] px-1 py-px rounded-sm font-medium"
                style={{ backgroundColor: color, color: "#000" }}
              >
                {o.label} {(o.confidence * 100).toFixed(0)}%
              </span>
            </div>
          );
        })}
      </div>
      <div className="absolute top-2 right-2 text-[11px] bg-black/70 text-zinc-200 px-1.5 py-0.5 rounded">
        t={fmtTime(frame.sample.timestamp_s)}
      </div>
    </div>
  );
}

function InfoPanel({
  frame,
  clip,
  videoColors,
  avgShot,
}: {
  frame: Frame;
  clip: Clip;
  videoColors: [number, number, number][];
  avgShot: number;
}) {
  const tags = topTags(frame.tags);
  return (
    <div className="p-4 text-sm space-y-4">
      <section>
        <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">Clip</h3>
        <div className="text-zinc-300">
          #{clip.index} · {fmtTime(clip.start_s)}–{fmtTime(clip.end_s)} (
          {(clip.end_s - clip.start_s).toFixed(2)}s)
        </div>
        <div className="text-xs text-zinc-500 mt-1 flex flex-wrap gap-x-3 gap-y-0.5">
          {clip.shot_type && <span>shot: {clip.shot_type}</span>}
          {clip.camera_move && <span>camera: {clip.camera_move}</span>}
          {clip.is_screen_recording && <span>screen-rec</span>}
          {clip.speech_present && <span>speech</span>}
          <span>avg: {avgShot.toFixed(2)}s</span>
        </div>
      </section>

      {frame.caption && (
        <section>
          <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">Caption</h3>
          <p className="text-zinc-300 leading-snug">{frame.caption}</p>
        </section>
      )}

      <section>
        <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
          Detections ({frame.objects.length}) · persons: {frame.person_count}
        </h3>
        {frame.objects.length === 0 ? (
          <div className="text-zinc-600 text-xs">none</div>
        ) : (
          <ul className="space-y-1">
            {frame.objects.map((o, i) => (
              <li key={i} className="flex items-center gap-2 text-xs">
                <span
                  className="inline-block w-2 h-2 rounded-sm"
                  style={{ backgroundColor: colorForLabel(o.label) }}
                />
                <span className="text-zinc-300">{o.label}</span>
                <span className="text-zinc-500 ml-auto">
                  {(o.confidence * 100).toFixed(0)}%
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section>
        <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">Tags</h3>
        <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          {tags.map(({ category, items }) => (
            <div key={category} className="contents">
              <span className="text-zinc-500">{category}</span>
              <span className="text-zinc-300">
                {items
                  .map(([l, v]) => `${l} (${(v * 100).toFixed(0)}%)`)
                  .join(", ")}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
          Frame dominant colors
        </h3>
        <ColorSwatches colors={frame.dominant_colors} />
      </section>

      <section>
        <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
          Video dominant colors
        </h3>
        <ColorSwatches colors={videoColors} />
      </section>

      {frame.onscreen_text && (
        <section>
          <h3 className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
            Onscreen text
          </h3>
          <p className="text-zinc-300 text-xs whitespace-pre-wrap">
            {frame.onscreen_text}
          </p>
        </section>
      )}
    </div>
  );
}

function ColorSwatches({ colors }: { colors: [number, number, number][] }) {
  if (!colors?.length) return <div className="text-zinc-600 text-xs">none</div>;
  return (
    <div className="flex gap-1">
      {colors.map((c, i) => (
        <div
          key={i}
          className="w-8 h-8 rounded border border-zinc-800"
          style={{ backgroundColor: rgbCss(c) }}
          title={`rgb(${c.join(", ")})`}
        />
      ))}
    </div>
  );
}
