// frontend/lib/api.ts
// Thin client around backend FastAPI. All paths match backend/main.py routes.

import type {
  HistoryMessage,
  PersonaArchive,
  ProcessResponse,
  Stranger,
} from "./types";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";

function url(path: string): string {
  return `${BACKEND_URL.replace(/\/$/, "")}${path}`;
}

async function jsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status} ${res.statusText} — ${body.slice(0, 200)}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchStrangers(): Promise<Stranger[]> {
  const res = await fetch(url("/strangers"), { cache: "no-store" });
  return jsonOrThrow<Stranger[]>(res);
}

export async function fetchPersona(userId = "default_user"): Promise<PersonaArchive> {
  const res = await fetch(url(`/persona?user_id=${encodeURIComponent(userId)}`), {
    cache: "no-store",
  });
  return jsonOrThrow<PersonaArchive>(res);
}

export interface ProcessRequest {
  text: string;
  history: HistoryMessage[];
  user_id?: string;
  stranger_id?: string;
}

export async function processMessage(
  req: ProcessRequest,
): Promise<ProcessResponse> {
  const res = await fetch(url("/process_message"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return jsonOrThrow<ProcessResponse>(res);
}
