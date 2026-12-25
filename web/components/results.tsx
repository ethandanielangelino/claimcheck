import { dollars, percent, setName, wait } from "@/lib/names";
import type { Summary } from "@/lib/results";

const ORDER = ["always_supported", "word_overlap", "minicheck", "claimcheck", "claimcheck.int8"];
const LOW = 0.4;
const place = (v: number) => `${((Math.max(LOW, v) - LOW) / (1 - LOW)) * 100}%`;

function rank(key: string) {
  const i = ORDER.indexOf(key);
  return i < 0 ? ORDER.length : i;
}

export function Results({ data }: { data: Summary }) {
  // Seeds and training comparisons are in the model card; the site shows one row per method.
  const methods = Object.entries(data.methods).filter(([k]) => !/-s\d/.test(k)).sort(([a], [b]) => rank(a) - rank(b));
  const sets = [...new Set(methods.flatMap(([, m]) => Object.keys(m.datasets)))].sort((a, b) => Object.keys(data.methods).length && setName(a).localeCompare(setName(b)));
  const real = methods.filter(([k]) => k !== "always_supported");
  const winners = sets.map((s) => real.filter(([, m]) => m.datasets[s]).sort(([, a], [, b]) => b.datasets[s].balanced_accuracy.value - a.datasets[s].balanced_accuracy.value)[0][1]);
  const same = new Set(winners.map((w) => w.name)).size === 1;
  const values = sets.map((s, i) => winners[i].datasets[s].balanced_accuracy.value);
  const title = same
    ? `${winners[0].name} scores ${percent(Math.min(...values))} to ${percent(Math.max(...values))} across ${sets.length} test sets, where guessing gets 50%`
    : `No single method wins on all ${sets.length} test sets`;

  return (
    <div className="sheet p-5 sm:p-8">
      <h3 className="mb-6 max-w-prose text-xl font-semibold">{title}</h3>
      <div className="space-y-7">
        {sets.map((s) => (
          <div key={s}>
            <h4 className="mb-1 font-semibold">{setName(s)}</h4>
            {methods.filter(([, m]) => m.datasets[s]).map(([k, m]) => {
              const r = m.datasets[s].balanced_accuracy;
              return (
                <div key={k} className="grid grid-cols-[1fr_auto] items-center gap-x-4 py-1 sm:grid-cols-[14rem_1fr_4rem]">
                  <span>{m.name}</span>
                  <span aria-hidden="true" className="relative order-3 col-span-2 h-6 border-b border-line sm:order-none sm:col-span-1">
                    <span className="absolute inset-y-0 w-px bg-line" style={{ left: place(0.5) }} />
                    <span className="absolute top-2.5 h-1 bg-blue/45" style={{ left: place(r.low), width: `calc(${place(r.high)} - ${place(r.low)})` }} />
                    <span className="absolute top-1.5 size-3 -translate-x-1/2 rounded-full bg-blue" style={{ left: place(r.value) }} />
                  </span>
                  <span className="text-right tabular-nums">{percent(r.value)}</span>
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <p className="mt-6 max-w-prose text-soft">
        Dots show balanced accuracy on a scale from 40% to 100%. Bars show the 95% range. The upright line marks 50%, which is what guessing gets.
      </p>
      <details className="mt-2">
        <summary>Show these numbers as a table</summary>
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Results by test set">
          <table className="w-full min-w-3xl">
            <thead><tr><th scope="col">Test set</th><th scope="col">Method</th><th scope="col">Claims</th><th scope="col">Balanced accuracy</th><th scope="col">95% range</th><th scope="col">Bad claims caught</th><th scope="col">Per 1,000 claims</th><th scope="col">Typical wait</th></tr></thead>
            <tbody>
              {sets.flatMap((s) => methods.filter(([, m]) => m.datasets[s]).map(([k, m]) => {
                const d = m.datasets[s];
                return <tr key={s + k}><th scope="row" className="font-normal">{setName(s)}</th><td>{m.name}</td><td>{d.claims.toLocaleString("en")}</td><td>{percent(d.balanced_accuracy.value)}</td><td>{percent(d.balanced_accuracy.low)} to {percent(d.balanced_accuracy.high)}</td><td>{d.unsupported_caught === null ? "n/a" : percent(d.unsupported_caught)}</td><td>{dollars(d.usd_per_1000_claims)}</td><td>{wait(d.speed.typical_ms)}</td></tr>;
              }))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
