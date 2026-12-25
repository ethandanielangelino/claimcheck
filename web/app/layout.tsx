import type { Metadata } from "next";
import Link from "next/link";
import { ThemeProvider } from "next-themes";
import "@fontsource-variable/archivo";
import "@fontsource-variable/literata";
import "./globals.css";
import { ThemeSelect } from "@/components/theme-select";

export const metadata: Metadata = {
  title: { default: "ClaimCheck", template: "%s | ClaimCheck" },
  description: "Check whether an AI-written text matches its source, claim by claim.",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        <ThemeProvider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange>
          <a href="#main" className="button sr-only focus:not-sr-only focus:absolute focus:z-10">
            Skip to content
          </a>
          <header className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 px-4 py-3 sm:px-6">
            <Link href="/" className="flex min-h-11 items-center font-serif text-xl font-bold">
              ClaimCheck
            </Link>
            <nav aria-label="Main" className="flex flex-wrap items-center gap-x-5">
              <Link className="flex min-h-11 items-center underline-offset-4 hover:underline" href="/#dial">
                Cost dial
              </Link>
              <Link className="flex min-h-11 items-center underline-offset-4 hover:underline" href="/#results">
                Results
              </Link>
              <Link className="flex min-h-11 items-center underline-offset-4 hover:underline" href="/report">
                Report
              </Link>
              <ThemeSelect />
            </nav>
          </header>
          <main id="main" className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
            {children}
          </main>
          <footer className="mx-auto max-w-6xl px-4 pb-10 text-soft sm:px-6">
            Built by Ethan Daniel Angelino. A label here is a prompt to look at the source, not a verdict.
          </footer>
        </ThemeProvider>
      </body>
    </html>
  );
}
