export type Label = "supported" | "contradicted" | "not_found";

export type Claim = {
  start: number;
  end: number;
  claim: string;
  label: Label;
  confidence: number | null;
  evidence_start: number | null;
  evidence_end: number | null;
  checked_by: string;
};

export const WORDS: Record<Label, string> = {
  supported: "Supported",
  contradicted: "Contradicted",
  not_found: "Not found",
};

const SOURCE = `Eastside Community Clinic opened in March 2019 on Marsh Lane. It has 40 beds and treats adults only.
In 2024 the clinic saw 18,200 patients, up from 15,900 the year before. The average wait fell from 52 minutes to 38 minutes after a new booking system was introduced.
Dr Tan, who leads the clinic, said staffing remains the biggest worry. Two wards may close for repairs next spring.`;

const TEXT = `Eastside Community Clinic opened in 2019 and has 40 beds. It saw 18,200 patients in 2024, more than the year before. The average wait rose to 52 minutes. Patients praised the friendly staff. Dr Tan said staffing is the clinic's biggest worry.`;

function mark(claim: string, label: Label, evidence?: string): Claim {
  const start = TEXT.indexOf(claim);
  const from = evidence ? SOURCE.indexOf(evidence) : -1;
  if (start < 0 || (evidence && from < 0)) throw new Error(`Example text is out of step: ${claim}`);
  return {
    start,
    end: start + claim.length,
    claim,
    label,
    confidence: null,
    evidence_start: evidence ? from : null,
    evidence_end: evidence ? from + evidence.length : null,
    checked_by: "hand",
  };
}

/** Made up and marked by hand, so the page never presents it as a model result. */
export const EXAMPLE = {
  source: SOURCE,
  text: TEXT,
  claims: [
    mark("Eastside Community Clinic opened in 2019 and has 40 beds.", "supported", "It has 40 beds and treats adults only."),
    mark("It saw 18,200 patients in 2024, more than the year before.", "supported", "In 2024 the clinic saw 18,200 patients, up from 15,900 the year before."),
    mark("The average wait rose to 52 minutes.", "contradicted", "The average wait fell from 52 minutes to 38 minutes after a new booking system was introduced."),
    mark("Patients praised the friendly staff.", "not_found"),
    mark("Dr Tan said staffing is the clinic's biggest worry.", "supported", "Dr Tan, who leads the clinic, said staffing remains the biggest worry."),
  ],
};
