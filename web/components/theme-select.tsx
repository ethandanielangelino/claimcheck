"use client";

import { useTheme } from "next-themes";
import { useSyncExternalStore } from "react";

const never = () => () => {};

export function ThemeSelect() {
  const { theme, setTheme } = useTheme();
  const ready = useSyncExternalStore(never, () => true, () => false);
  return (
    <select
      aria-label="Colour theme"
      className="min-h-11 border border-line bg-sheet px-2 text-ink"
      value={ready ? theme : "system"}
      onChange={(e) => setTheme(e.target.value)}
    >
      <option value="system">System theme</option>
      <option value="light">Light</option>
      <option value="dark">Dark</option>
    </select>
  );
}
