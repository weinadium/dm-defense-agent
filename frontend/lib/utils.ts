// frontend/lib/utils.ts
import clsx, { type ClassValue } from "clsx";

import type { Route, Stranger } from "./types";

export function cn(...inputs: ClassValue[]): string {
  return clsx(inputs);
}

// Map intent prefix → route. Mirrors backend/agents/_routing.py:decide_route.
export function deriveRoute(intentTags: string[]): Route {
  if (!intentTags.length) return "human";
  const prefixes = new Set(intentTags.map((t) => t[0]));
  if (prefixes.has("C")) return "alert";
  if (prefixes.has("D")) return "managed";
  return "human";
}

// Use the highest-priority single tag (C > D > B > A). Matches backend primary_intent.
export function primaryIntent(intentTags: string[]): string | null {
  if (!intentTags.length) return null;
  for (const p of ["C", "D", "B", "A"]) {
    const hit = intentTags.find((t) => t.startsWith(p));
    if (hit) return hit;
  }
  return intentTags[0];
}

export function routeColor(route: Route): {
  dot: string;
  badgeClass: string;
  border: string;
  bg: string;
  textStrong: string;
  label: string;
} {
  switch (route) {
    case "alert":
      return {
        dot: "🟥",
        badgeClass: "bg-red-100 text-red-800 border border-red-200",
        border: "border-red-200",
        bg: "bg-red-50",
        textStrong: "text-red-900",
        label: "预警",
      };
    case "managed":
      return {
        dot: "🟨",
        badgeClass: "bg-amber-100 text-amber-800 border border-amber-200",
        border: "border-amber-200",
        bg: "bg-amber-50",
        textStrong: "text-amber-900",
        label: "托管",
      };
    case "human":
    default:
      return {
        dot: "🟩",
        badgeClass: "bg-green-100 text-green-800 border border-green-200",
        border: "border-green-200",
        bg: "bg-green-50",
        textStrong: "text-green-900",
        label: "真人",
      };
  }
}

// Backend stores avatar as a filename; we don't have actual PNGs, so map
// stranger_id → stable emoji deterministically. Matches the visual sense
// of the mockup without claiming we shipped real images.
const AVATAR_EMOJIS = [
  "🧔🏻",
  "👨",
  "🧑‍💼",
  "🧑",
  "🧓",
  "🧑‍🦱",
  "👨‍🦱",
  "🕴️",
  "👨‍💻",
  "🧑‍🎓",
  "👩‍🎨",
  "👩",
  "👩‍🦰",
  "🧑‍🚀",
  "🧙",
];

export function avatarFor(stranger: Pick<Stranger, "stranger_id" | "avatar">): string {
  // Deterministic hash of stranger_id → index into AVATAR_EMOJIS.
  let h = 0;
  for (const c of stranger.stranger_id) h = (h * 31 + c.charCodeAt(0)) | 0;
  return AVATAR_EMOJIS[Math.abs(h) % AVATAR_EMOJIS.length];
}

const SORT_ORDER: Record<Route, number> = { alert: 0, managed: 1, human: 2 };

export function sortByRoute<T extends { route: Route }>(items: T[]): T[] {
  return [...items].sort((a, b) => SORT_ORDER[a.route] - SORT_ORDER[b.route]);
}

// Pretty print numeric distance/score with 2 decimals + safe NaN.
export function fmt(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}
