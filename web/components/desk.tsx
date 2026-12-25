"use client";

import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { WORDS, type Claim, type Label } from "@/lib/claims";

type Thread = { i: number; label: Label; d: string };

/** The proofreading marks: a tick, a deletion loop, and a caret for "something is missing". */
export function Mark({ label }: { label: Label }) {
  const paths: Record<Label, string> = {
    supported: "M4 13 L9 19 L20 5",
    contradicted: "M3 19 C8 10 13 4 17 5 C21 7 14 13 11 11 C9 8 16 12 21 18",
    not_found: "M4 19 L12 6 L20 19",
  };
  return (
    <svg data-label={label} viewBox="0 0 24 24" className="size-6 shrink-0" aria-hidden="true">
      <path d={paths[label]} fill="none" stroke="var(--pencil)" strokeWidth="2.75" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Source({ source, claims, active }: { source: string; claims: Claim[]; active: number | null }) {
  const places = new Map<string, { start: number; end: number; owners: number[] }>();
  claims.forEach((c, i) => {
    if (c.evidence_start === null || c.evidence_end === null) return;
    const key = `${c.evidence_start}-${c.evidence_end}`;
    const place = places.get(key) ?? { start: c.evidence_start, end: c.evidence_end, owners: [] };
    place.owners.push(i);
    places.set(key, place);
  });
  const parts: React.ReactNode[] = [];
  let at = 0;
  for (const p of [...places.values()].sort((a, b) => a.start - b.start)) {
    parts.push(source.slice(at, p.start));
    const lead = active !== null && p.owners.includes(active) ? active : p.owners[0];
    parts.push(
      <mark key={p.start} className="evidence" data-owners={p.owners.join(" ")} data-label={claims[lead].label} data-active={active !== null && p.owners.includes(active)}>
        {source.slice(p.start, p.end)}
      </mark>,
    );
    at = p.end;
  }
  parts.push(source.slice(at));
  return <p className="proof whitespace-pre-line">{parts}</p>;
}

export function Desk({ source, text, claims }: { source: string; text: string; claims: Claim[] }) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<number | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [threads, setThreads] = useState<Thread[]>([]);

  const measure = useCallback(() => {
    const root = box.current;
    if (!root) return;
    const sheets = root.querySelectorAll<HTMLElement>(".sheet");
    const [left, right] = [sheets[0].getBoundingClientRect(), sheets[1].getBoundingClientRect()];
    if (right.left <= left.right) return setThreads([]); // stacked on a phone: no lines
    const zero = root.getBoundingClientRect();
    const next: Thread[] = [];
    root.querySelectorAll<HTMLElement>("[data-claim]").forEach((row) => {
      const i = Number(row.dataset.claim);
      const from = root.querySelector(`[data-owners~="${i}"]`);
      if (!from) return;
      // Leave from the line that reaches furthest right, so the thread never underlines other words.
      const last = [...from.getClientRects()].reduce((a, b) => (b.right > a.right + 1 ? b : a));
      const start = row.getBoundingClientRect();
      const x1 = last.right - zero.left;
      const edge = left.right - zero.left;
      const x2 = right.left - zero.left + 14;
      const y1 = last.bottom - zero.top - 1;
      const y2 = start.top - zero.top + 24;
      const middle = (edge + x2) / 2;
      next.push({ i, label: row.dataset.label as Label, d: `M${x1} ${y1} L${edge} ${y1} C${middle} ${y1} ${middle} ${y2} ${x2} ${y2}` });
    });
    setThreads(next);
  }, []);

  useLayoutEffect(measure, [measure, claims, open]);
  useEffect(() => {
    const watch = new ResizeObserver(measure);
    if (box.current) watch.observe(box.current);
    void document.fonts?.ready.then(measure);
    return () => watch.disconnect();
  }, [measure]);

  const rows: React.ReactNode[] = [];
  let at = 0;
  claims.forEach((c, i) => {
    const between = text.slice(at, c.start).replace(/^[\s\-*•]+|[\s\-*•]+$/g, "");
    if (between) rows.push(<p key={`t${i}`} className="proof px-2 py-1 text-soft">{between}</p>);
    at = c.end;
    const quote = c.evidence_start === null || c.evidence_end === null ? null : source.slice(c.evidence_start, c.evidence_end);
    const shown = open === i;
    rows.push(
      <div key={i} data-label={c.label}>
        <button
          type="button"
          data-claim={i}
          data-label={c.label}
          aria-expanded={shown}
          aria-controls={`${id}-${i}`}
          className={`flex min-h-11 w-full gap-3 px-2 py-2 text-left ${active === i ? "bg-wash" : ""}`}
          onClick={() => { setOpen(shown ? null : i); setActive(shown ? null : i); }}
          onMouseEnter={() => setActive(i)}
          onMouseLeave={() => setActive(open)}
          onFocus={() => setActive(i)}
          onBlur={() => setActive(open)}
        >
          <Mark label={c.label} />
          <span>
            <span className="proof claim-text block">{c.claim}</span>
            <span className="font-semibold" style={{ color: "var(--pencil)" }}>{WORDS[c.label]}</span>
            {c.confidence !== null && <span className="text-soft">, {Math.round(c.confidence * 100)}% confident</span>}
          </span>
        </button>
        <div id={`${id}-${i}`} hidden={!shown} className="mb-2 ml-11 border-l-4 py-1 pl-3" style={{ borderColor: "var(--pencil)" }}>
          <p className="text-soft">{quote ? (c.label === "not_found" ? "Closest sentence in the source:" : "The source says:") : "Nothing in the source comes close to this."}</p>
          {quote && <p className="proof">{quote}</p>}
        </div>
      </div>,
    );
  });
  const rest = text.slice(at).trim();
  if (rest) rows.push(<p key="rest" className="proof px-2 py-1 text-soft">{rest}</p>);

  return (
    <div ref={box} className="relative grid gap-6 lg:grid-cols-[1fr_1fr] lg:gap-24">
      <section aria-labelledby={`${id}-s`} className="sheet order-2 p-5 sm:p-8 lg:order-1">
        <h3 id={`${id}-s`} className="mb-3 text-lg font-semibold">The source</h3>
        <Source source={source} claims={claims} active={active} />
      </section>
      <section aria-labelledby={`${id}-t`} className="sheet order-1 self-start px-3 py-5 sm:px-6 sm:py-8 lg:order-2">
        <h3 id={`${id}-t`} className="mb-3 px-2 text-lg font-semibold">What the AI wrote</h3>
        {rows}
      </section>
      <svg className="threads pointer-events-none absolute inset-0 size-full overflow-visible" data-any={active !== null} aria-hidden="true">
        {threads.map((t) => (
          <path key={t.i} d={t.d} pathLength={1} className="thread" data-label={t.label} data-active={active === t.i} style={{ "--i": t.i } as React.CSSProperties} />
        ))}
      </svg>
    </div>
  );
}
