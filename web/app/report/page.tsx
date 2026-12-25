import type { Metadata } from "next";
import { report } from "@/lib/results";

export const metadata: Metadata = { title: "Report" };

export default function Report() {
  if (report()) throw new Error("results/report.json exists: build the report view for it.");
  return (
    <div className="max-w-prose pt-8 sm:pt-14">
      <h1 className="font-serif text-4xl leading-tight font-bold text-balance">Which AI models add the most claims their source does not support?</h1>
      <p className="mt-5 text-lg"><strong>There are no results yet.</strong> This page will stay empty until the test has been run.</p>
      <h2 className="mt-10 font-serif text-2xl font-semibold">How the test will work</h2>
      <ul className="mt-3 list-disc space-y-2 pl-5">
        <li>Three models each summarise the same 50 open-licence papers about health in Singapore, with the same prompt.</li>
        <li>ClaimCheck labels every claim in the 150 summaries.</li>
        <li>I label a random sample by hand, to correct for the checker&rsquo;s own mistakes.</li>
        <li>Where two models&rsquo; ranges overlap, the report will say it cannot tell them apart.</li>
      </ul>
    </div>
  );
}
