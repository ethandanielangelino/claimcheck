"use client";

import { useState } from "react";
import { dollars, percent, setName, wait } from "@/lib/names";
import type { Cascade } from "@/lib/results";

const W = 640, H = 340, L = 56, R = 20, T = 16, B = 48;

export function Dial({ data }: { data: Cascade }) {
  const names = Object.keys(data.sets).filter((n) => !n.endsWith("_val"));
  const [name, setName_] = useState(names[0]);
  const points = data.sets[name];
  const start = points.findIndex((p) => p.dial === data.recommended_dial);
  const [at, setAt] = useState(Math.max(0, start));
  const now = points[at];
  const all = points[points.length - 1];

  const maxCost = Math.max(...points.map((p) => p.usd_per_1000_claims)) || 1;
  const low = Math.floor(Math.min(...points.map((p) => p.balanced_accuracy.low)) * 20) / 20;
  const high = Math.min(1, Math.ceil(Math.max(...points.map((p) => p.balanced_accuracy.high)) * 20) / 20);
  const x = (usd: number) => L + (usd / maxCost) * (W - L - R);
  const y = (v: number) => T + ((high - v) / (high - low)) * (H - T - B);
  const path = (get: (p: (typeof points)[0]) => number) => points.map((p) => `${x(p.usd_per_1000_claims)},${y(get(p))}`);
  const ticks = Array.from({ length: Math.round((high - low) / 0.05) + 1 }, (_, i) => low + i * 0.05);

  const gap = (all.balanced_accuracy.value - now.balanced_accuracy.value) * 100;
  const compared = Math.abs(gap) < 0.05 ? "scores the same as" : `scores ${Math.abs(gap).toFixed(1)} points ${gap > 0 ? "lower" : "higher"} than`;
  const asked = now.share_sent === 0 ? "Never asking the large model" : `Asking the large model about ${percent(now.share_sent)} of claims`;
  const title = now.share_sent === 1 ? "Asking the large model about every claim costs the most" : `${asked} ${compared} asking it about all of them`;

  function follow(e: React.PointerEvent<SVGSVGElement>) {
    if (e.type === "pointermove" && !e.buttons) return;
    const box = e.currentTarget.getBoundingClientRect();
    const cost = (((e.clientX - box.left) / box.width) * W - L) / (W - L - R) * maxCost;
    let best = 0;
    points.forEach((p, i) => { if (Math.abs(p.usd_per_1000_claims - cost) < Math.abs(points[best].usd_per_1000_claims - cost)) best = i; });
    setAt(best);
  }

  return (
    <div className="sheet p-5 sm:p-8">
      {data.sample && (
        <p className="mb-5 border-2 border-dashed border-line p-4">
          <strong>Simulated numbers.</strong> The real runs have not finished, so this dial shows how it will work. It describes no real model.
        </p>
      )}
      <h3 className="min-h-14 max-w-prose text-xl font-semibold">{title}</h3>
      <div className="mt-5 grid gap-8 lg:grid-cols-[2fr_3fr]">
        <div>
          {names.length > 1 && (
            <label className="mb-5 block font-semibold">
              Test set
              <select className="mt-1 block min-h-11 w-full border border-line bg-sheet px-2 font-normal" value={name} onChange={(e) => setName_(e.target.value)}>
                {names.map((n) => <option key={n} value={n}>{setName(n)}</option>)}
              </select>
            </label>
          )}
          <label htmlFor="dial-input" className="font-semibold">How readily to ask the large model</label>
          <input id="dial-input" type="range" min={0} max={points.length - 1} step={1} value={at} onChange={(e) => setAt(Number(e.target.value))} aria-valuetext={`${percent(now.share_sent)} of claims sent, ${percent(now.balanced_accuracy.value)} accuracy, ${dollars(now.usd_per_1000_claims)} per 1,000 claims`} />
          <div className="flex justify-between text-soft"><span>Never</span><span>Always</span></div>
          <dl className="mt-5 grid grid-cols-[auto_1fr] gap-x-5 gap-y-2">
            <dt className="text-soft">Balanced accuracy</dt>
            <dd className="tabular-nums"><strong>{percent(now.balanced_accuracy.value)}</strong> ({percent(now.balanced_accuracy.low)} to {percent(now.balanced_accuracy.high)})</dd>
            <dt className="text-soft">Cost per 1,000 claims</dt>
            <dd className="tabular-nums"><strong>{dollars(now.usd_per_1000_claims)}</strong></dd>
            <dt className="text-soft">Typical wait per claim</dt>
            <dd className="tabular-nums"><strong>{wait(now.typical_ms)}</strong>, slowest 5% over {wait(now.slowest_5pct_ms)}</dd>
          </dl>
          <button type="button" className="button-plain mt-5" onClick={() => setAt(Math.max(0, start))}>Use the recommended setting</button>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full cursor-crosshair touch-pan-y select-none" role="img" aria-label={`Line chart of balanced accuracy against cost. ${title}.`} onPointerDown={follow} onPointerMove={follow}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke="var(--line)" strokeOpacity="0.35" />
              <text x={L - 8} y={y(t) + 5} textAnchor="end" fontSize="15" fill="var(--soft)">{Math.round(t * 100)}%</text>
            </g>
          ))}
          <polygon points={[...path((p) => p.balanced_accuracy.high), ...path((p) => p.balanced_accuracy.low).reverse()].join(" ")} fill="var(--blue)" fillOpacity="0.14" />
          <polyline points={path((p) => p.balanced_accuracy.value).join(" ")} fill="none" stroke="var(--blue)" strokeWidth="2.5" strokeLinejoin="round" />
          <line x1={x(now.usd_per_1000_claims)} x2={x(now.usd_per_1000_claims)} y1={T} y2={H - B} stroke="var(--ink)" strokeDasharray="4 4" />
          <circle cx={x(now.usd_per_1000_claims)} cy={y(now.balanced_accuracy.value)} r="8" fill="var(--blue)" stroke="var(--sheet)" strokeWidth="3" />
          <text x={L} y={H - B + 22} fontSize="15" fill="var(--soft)">$0</text>
          <text x={W - R} y={H - B + 22} fontSize="15" fill="var(--soft)" textAnchor="end">{dollars(maxCost)}</text>
          <text x={(L + W - R) / 2} y={H - 6} fontSize="15" fill="var(--soft)" textAnchor="middle">Cost per 1,000 claims</text>
        </svg>
      </div>
      <p className="mt-2 text-soft">The shaded band is the 95% range.</p>
      <details className="mt-2">
        <summary>Show these numbers as a table</summary>
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Cost dial numbers">
          <table className="w-full min-w-xl">
            <thead><tr><th scope="col">Claims sent</th><th scope="col">Balanced accuracy</th><th scope="col">95% range</th><th scope="col">Per 1,000 claims</th><th scope="col">Typical wait</th></tr></thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.dial}><th scope="row" className="font-normal">{percent(p.share_sent)}</th><td>{percent(p.balanced_accuracy.value)}</td><td>{percent(p.balanced_accuracy.low)} to {percent(p.balanced_accuracy.high)}</td><td>{dollars(p.usd_per_1000_claims)}</td><td>{wait(p.typical_ms)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
