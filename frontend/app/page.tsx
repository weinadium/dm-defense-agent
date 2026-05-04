"use client";

import { useEffect, useMemo, useState } from "react";
import { Settings2 } from "lucide-react";

import AlertPanel from "@/components/alert-panel";
import ChatPanel from "@/components/chat-panel";
import StrangerList from "@/components/stranger-list";
import { fetchPersona, fetchStrangers, processMessage } from "@/lib/api";
import type {
  PersonaArchive,
  ProcessResponse,
  Stranger,
  StrangerSession,
} from "@/lib/types";

function newSession(stranger_id: string): StrangerSession {
  return {
    stranger_id,
    currentStep: -1,
    turns: [],
    lastResponse: null,
    inFlight: false,
    error: null,
  };
}

export default function HomePage() {
  const [strangers, setStrangers] = useState<Stranger[]>([]);
  const [persona, setPersona] = useState<PersonaArchive | null>(null);
  const [sessions, setSessions] = useState<Record<string, StrangerSession>>({});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [debugMode, setDebugMode] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);

  // ----- bootstrap: load strangers + persona -----
  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const [list, p] = await Promise.all([
          fetchStrangers(),
          fetchPersona().catch(() => null),
        ]);
        if (cancelled) return;
        setStrangers(list);
        setPersona(p);
        if (list.length > 0) setSelectedId(list[0].stranger_id);

        // initialise per-stranger session map
        const initial: Record<string, StrangerSession> = {};
        for (const s of list) initial[s.stranger_id] = newSession(s.stranger_id);
        setSessions(initial);
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        setBootError(msg);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  const selected = useMemo(
    () => strangers.find((s) => s.stranger_id === selectedId) ?? null,
    [strangers, selectedId],
  );
  const session = selectedId ? sessions[selectedId] : null;

  // ----- 推进下一句: 把脚本下一行喂给 backend, 更新 session -----
  async function handleAdvance() {
    if (!selected || !session) return;
    if (session.inFlight) return;
    const nextStep = session.currentStep + 1;
    if (nextStep >= selected.script.length) return;

    const nextText = selected.script[nextStep];
    const incomingTurn = {
      from: selected.name,
      text: nextText,
      step: nextStep + 1,
      ts: Date.now(),
    };

    // optimistic: show 对方消息 + flip inFlight
    setSessions((prev) => ({
      ...prev,
      [selected.stranger_id]: {
        ...session,
        currentStep: nextStep,
        turns: [...session.turns, incomingTurn],
        inFlight: true,
        error: null,
      },
    }));

    try {
      // history 必须是 backend 接受的 [{from,text}] (注意 backend 用 alias)
      const history = [...session.turns, incomingTurn].map((t) => ({
        from: t.from,
        text: t.text,
      }));

      const res: ProcessResponse = await processMessage({
        text: nextText,
        history,
        stranger_id: selected.stranger_id,
      });

      setSessions((prev) => {
        const cur = prev[selected.stranger_id];
        if (!cur) return prev;
        const newTurns = [...cur.turns];
        if (res.route === "managed" && res.reply && res.reply.length > 0) {
          newTurns.push({
            from: "γ AI",
            text: res.reply,
            isAi: true,
            ts: Date.now(),
          });
        }
        return {
          ...prev,
          [selected.stranger_id]: {
            ...cur,
            turns: newTurns,
            lastResponse: res,
            inFlight: false,
            error: null,
          },
        };
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setSessions((prev) => {
        const cur = prev[selected.stranger_id];
        if (!cur) return prev;
        return {
          ...prev,
          [selected.stranger_id]: { ...cur, inFlight: false, error: msg },
        };
      });
    }
  }

  // ----- 头部用户摘要 -----
  const userSummary = useMemo(() => {
    if (!persona) return "当前用户: default_user";
    const base = persona["基本盘"] ?? {};
    const style = persona["回复风格"] ?? {};
    const ageBucket = base["年龄段"]?.replace(/-.*/, "");
    const sex = base["性别"];
    const ageSex = ageBucket && sex ? `${ageBucket}${sex}` : null;
    const tone = typeof style["语气"] === "string" ? (style["语气"] as string) : null;
    const parts = [persona.display_name, ageSex, base["MBTI"], tone].filter(Boolean);
    return `当前用户: ${parts.join(" · ")}`;
  }, [persona]);

  return (
    <div className="flex h-screen flex-col">
      <Header
        userSummary={userSummary}
        debugMode={debugMode}
        onDebugChange={setDebugMode}
      />

      {bootError ? (
        <BootErrorBanner message={bootError} />
      ) : (
        <main className="grid flex-1 min-h-0 grid-cols-[300px_1fr_380px]">
          <StrangerList
            strangers={strangers}
            sessions={sessions}
            selectedId={selectedId}
            onSelect={setSelectedId}
          />
          <ChatPanel
            stranger={selected}
            session={session}
            onAdvance={handleAdvance}
          />
          <AlertPanel
            stranger={selected}
            session={session}
            debugMode={debugMode}
          />
        </main>
      )}
    </div>
  );
}

function Header(props: {
  userSummary: string;
  debugMode: boolean;
  onDebugChange: (v: boolean) => void;
}) {
  return (
    <header className="flex shrink-0 items-center justify-between border-b border-slate-200 bg-white px-6 py-3">
      <div className="flex items-center gap-3">
        <span className="text-2xl">🛡️</span>
        <div>
          <div className="text-base font-semibold">
            DM Defense Agent · 三栏防御助手
          </div>
          <div className="text-xs text-slate-500">
            β 分诊 → δ 反诈 / γ 代答 / 真人区 · LangGraph supervisor-specialist
          </div>
        </div>
      </div>
      <div className="flex items-center gap-4">
        <span className="text-xs text-slate-600">{props.userSummary}</span>
        <label className="flex cursor-pointer items-center gap-2 select-none text-sm">
          <input
            type="checkbox"
            checked={props.debugMode}
            onChange={(e) => props.onDebugChange(e.target.checked)}
            className="h-4 w-4 accent-slate-700"
          />
          <Settings2 className="h-4 w-4" />
          <span>调试模式</span>
        </label>
      </div>
    </header>
  );
}

function BootErrorBanner({ message }: { message: string }) {
  return (
    <div className="m-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
      <div className="font-semibold">无法连接到 backend</div>
      <div className="mt-1 text-xs">
        默认地址 <code className="rounded bg-white px-1">{process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000"}</code>
        ；请确认 <code className="rounded bg-white px-1">uvicorn backend.main:app</code> 已启动 (development_guide §5.5).
      </div>
      <pre className="mt-2 whitespace-pre-wrap rounded bg-white p-2 text-xs text-red-700">{message}</pre>
    </div>
  );
}
