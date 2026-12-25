import { Checker } from "@/components/checker";
import { Dial } from "@/components/dial";
import { Results } from "@/components/results";
import { cascade, summary } from "@/lib/results";

export default function Home() {
  const dial = cascade();
  const scores = summary();
  const trained = !!scores && Object.keys(scores.methods).some((m) => m.startsWith("claimcheck"));
  return (
    <>
      <div className="max-w-3xl pt-8 pb-10 sm:pt-14">
        <h1 className="font-serif text-4xl leading-tight font-bold text-balance sm:text-5xl">
          The AI sounds sure. Does its source agree?
        </h1>
        <p className="mt-4 max-w-prose text-lg">
          ClaimCheck reads an AI-written text against the document it came from. It marks each claim as supported, contradicted or not found, and shows you the sentence that decides it.
        </p>
      </div>
      <Checker />
      {dial && (
        <section id="dial" aria-labelledby="dial-title" className="scroll-mt-6 pt-20">
          <h2 id="dial-title" className="font-serif text-3xl font-bold">When is a large model worth paying for?</h2>
          <p className="mt-3 mb-6 max-w-prose">A small model answers every claim first. Only the ones it is unsure about go to a large, paid model. Move the dial to choose how readily it asks.</p>
          <Dial data={dial} />
        </section>
      )}
      {scores && (
        <section id="results" aria-labelledby="results-title" className="scroll-mt-6 pt-20">
          <h2 id="results-title" className="font-serif text-3xl font-bold">How often is each method right?</h2>
          <p className="mt-3 mb-6 max-w-prose">
            Balanced accuracy counts good and bad claims equally, so always answering &ldquo;supported&rdquo; cannot win.
            {!trained && " My own model is not trained yet. These are the simple methods it has to beat."}
          </p>
          <Results data={scores} />
        </section>
      )}
    </>
  );
}
