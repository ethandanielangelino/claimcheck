import fs from "node:fs";
import path from "node:path";

export type Range = { value: number; low: number; high: number };
export type Point = {
  dial: number;
  share_sent: number;
  balanced_accuracy: Range;
  usd_per_1000_claims: number;
  typical_ms: number;
  slowest_5pct_ms: number;
};
export type Cascade = { sample?: boolean; small: string; large: string; recommended_dial: number; sets: Record<string, Point[]> };
export type Score = {
  claims: number;
  documents: number;
  balanced_accuracy: Range;
  unsupported_caught: number | null;
  usd_per_1000_claims: number;
  speed: { typical_ms: number; slowest_5pct_ms: number };
};
export type Summary = { methods: Record<string, { name: string; datasets: Record<string, Score> }> };

// Every number on this site comes from these files, which the Python scripts write.
const FOLDER = path.join(process.cwd(), "..", "results");

function load<T>(name: string): T | null {
  const file = path.join(FOLDER, name);
  return fs.existsSync(file) ? (JSON.parse(fs.readFileSync(file, "utf8")) as T) : null;
}

export const summary = () => load<Summary>("summary.json");
export const cascade = () => load<Cascade>("cascade.json") ?? load<Cascade>("samples/cascade.json");
export const report = () => load<Record<string, unknown>>("report.json");
