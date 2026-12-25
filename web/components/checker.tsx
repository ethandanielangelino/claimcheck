"use client";

import { useRef, useState } from "react";
import { Desk } from "@/components/desk";
import { EXAMPLE, type Claim } from "@/lib/claims";

const API = process.env.NEXT_PUBLIC_API_URL;
// Off by default: the large model costs money, and visitors' text would leave this server.
const LARGE = process.env.NEXT_PUBLIC_LARGE_MODEL === "on";
const MAX_SOURCE = 20_000;
const MAX_TEXT = 6_000;

type Shown = { source: string; text: string; claims: Claim[]; standIn: boolean; ms: number | null };
const START: Shown = { ...EXAMPLE, standIn: false, ms: null };

function Field(props: { id: string; label: string; value: string; max: number; rows: number; set: (v: string) => void }) {
  return (
    <div className="flex flex-col">
      <label htmlFor={props.id} className="mb-1 font-semibold">{props.label}</label>
      <textarea id={props.id} rows={props.rows} required maxLength={props.max} value={props.value} onChange={(e) => props.set(e.target.value)} aria-describedby={`${props.id}-n`} className="proof w-full border border-line bg-sheet p-3" />
      <span id={`${props.id}-n`} className="text-soft">{props.value.length.toLocaleString("en")} of {props.max.toLocaleString("en")} characters</span>
    </div>
  );
}

export function Checker() {
  const [shown, setShown] = useState(START);
  const [writing, setWriting] = useState(false);
  const [source, setSource] = useState("");
  const [text, setText] = useState("");
  const [large, setLarge] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const result = useRef<HTMLHeadingElement>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setProblem("");
    try {
      const reply = await fetch(`${API}/check`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ source, text, use_large_model: large }),
        signal: AbortSignal.timeout(90_000),
      });
      const body = await reply.json().catch(() => null);
      if (!reply.ok || !body) throw new Error(body?.detail ?? "The checker did not answer. Try again in a minute.");
      if (!body.claims.length) throw new Error("No checkable sentences found. Paste full sentences, not headings or questions.");
      setShown({ source, text, claims: body.claims, standIn: body.stand_in, ms: body.milliseconds });
      setWriting(false);
      requestAnimationFrame(() => result.current?.focus());
    } catch (error) {
      const offline = error instanceof TypeError || (error instanceof DOMException && error.name === "TimeoutError");
      setProblem(offline ? "The checker did not answer. It may be waking up, so try again in a minute." : (error as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const isExample = shown.ms === null;
  return (
    <section aria-labelledby="desk-title">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 id="desk-title" ref={result} tabIndex={-1} className="font-serif text-2xl font-semibold">
          {isExample ? "An example, made up and marked by hand" : "Your text, checked"}
        </h2>
        <div className="flex flex-wrap gap-3">
          {!isExample && <button type="button" className="button-plain" onClick={() => setShown(START)}>Show the example</button>}
          <button type="button" className="button" aria-expanded={writing} onClick={() => setWriting(!writing)}>
            {writing ? "Close" : "Check your own text"}
          </button>
        </div>
      </div>
      {writing && !API && <p role="status" className="sheet mb-6 p-5">The live checker is not online yet. The example below shows how it will look.</p>}
      {writing && API && (
        <form onSubmit={submit} className="mb-8">
          <div className="grid gap-5 lg:grid-cols-2">
            <Field id="source" label="Paste the source" rows={9} max={MAX_SOURCE} value={source} set={setSource} />
            <Field id="text" label="Paste what the AI wrote about it" rows={9} max={MAX_TEXT} value={text} set={setText} />
          </div>
          {LARGE && <label className="mt-3 flex min-h-11 items-start gap-3 py-2">
            <input type="checkbox" className="mt-0.5 size-6 shrink-0" checked={large} onChange={(e) => setLarge(e.target.checked)} />
            <span>Send the claims my small model is unsure about to a large one. This sends your text to Google.</span>
          </label>}
          <p className="my-3 max-w-prose text-soft">Your text is checked in memory and not stored. Please do not paste anything private.</p>
          <button className="button" disabled={busy}>{busy ? "Checking" : "Check these claims"}</button>
          <p role="status" className="mt-3">{busy ? "Reading both texts. The first check after a quiet spell is slower while the server wakes up." : ""}</p>
          {problem && <p role="alert" className="sheet mt-3 p-4 font-semibold">{problem}</p>}
        </form>
      )}
      {shown.standIn && <p role="status" className="sheet mb-6 p-4"><strong>Stand-in checker.</strong> These labels come from simple word matching, because the trained model is not installed. Expect mistakes.</p>}
      <Desk key={shown.source + shown.text} source={shown.source} text={shown.text} claims={shown.claims} />
      {shown.ms !== null && <p className="mt-4 text-soft">Checked {shown.claims.length} claims in {(shown.ms / 1000).toFixed(1)} seconds.</p>}
    </section>
  );
}
