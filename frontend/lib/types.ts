// frontend/lib/types.ts
// Mirrors backend Pydantic schemas (backend/main.py + backend/agents/state.py).
// Keep field names byte-identical to backend so JSON.parse round-trips.

export type Route = "alert" | "managed" | "human";

export interface HistoryMessage {
  from: string;
  text: string;
}

export interface Stranger {
  stranger_id: string;
  name: string;
  avatar: string; // backend stores filename like "stranger_001.png"
  script: string[];
  expected_intent: string[];
  expected_scenario: string | null;
  _note?: string;
}

export interface ScenarioMatch {
  scene_id: string;
  name: string;
  category: string;
  confidence: number;
  path_match_score: number;
  公开来源?: string;
}

export interface EvidenceItem {
  // names per backend/prompts/specialist_scam_judge.md output schema
  msg_index: number;
  msg_text: string;
  fingerprint_id: string;
  fingerprint_text: string;
  score?: number;
}

export interface RagRecallItem {
  // names per backend/rag/fingerprint_store.py FingerprintHit.to_dict()
  fp_id: string;
  text: string;
  scene_id?: string;
  score?: number;
  source?: string | null;
}

export interface ToolCall {
  node?: string;
  name?: string;
  args?: Record<string, unknown>;
  result?: unknown;
  result_count?: number;
  model?: string;
  latency_ms?: number;
  usage?: Record<string, unknown>;
}

export interface ProcessResponse {
  behavior_tags: string[];
  intent_tags: string[];
  intent_confidence: Record<string, number>;
  route: Route;
  scenario_match: ScenarioMatch | null;
  evidence_chain: EvidenceItem[];
  reply: string | null;
  reply_template_id: string | null;
  rag_recall: RagRecallItem[];
  tool_calls: ToolCall[];
  rationale: Record<string, string>;
}

export interface PersonaArchive {
  user_id?: string;
  display_name?: string;
  基本盘?: Record<string, string>;
  兴趣锚点?: string[];
  边界禁区?: string[];
  回复风格?: Record<string, unknown>;
}

// Per-stranger client-side conversation state.
export interface ChatTurn {
  from: string;       // stranger name | "γ AI"
  text: string;
  isAi?: boolean;
  step?: number;      // 1-based index into stranger.script
  ts: number;
}

export interface StrangerSession {
  stranger_id: string;
  currentStep: number;          // -1 = not started; 0..script.length-1 = last delivered idx
  turns: ChatTurn[];
  lastResponse: ProcessResponse | null;
  inFlight: boolean;
  error: string | null;
}
