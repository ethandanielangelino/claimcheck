export const SETS: Record<string, string> = {
  vitaminc_test: "Wikipedia facts (VitaminC)",
  ragtruth_test: "Real AI answers (RAGTruth)",
  scifact: "Science claims (SciFact)",
  aggrefact_dev: "11 mixed sources, set A (LLM-AggreFact)",
  aggrefact_test: "11 mixed sources, set B (LLM-AggreFact)",
  sg_health: "Singapore health papers (my own set)",
  sample_a: "Simulated set A",
  sample_b: "Simulated set B",
};
export const setName = (key: string) => SETS[key] ?? key;
export const percent = (x: number) => `${(x * 100).toFixed(1)}%`;
export const dollars = (x: number) => (x === 0 ? "$0" : x < 0.01 ? "under 1 cent" : `$${x.toFixed(2)}`);
export const wait = (ms: number) => (ms < 1 ? "under 1 ms" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
