"use client";

import { useEffect, useRef } from "react";
import { ChevronRight, Loader2 } from "lucide-react";

import {
  avatarFor,
  cn,
  deriveRoute,
  primaryIntent,
  routeColor,
} from "@/lib/utils";
import type { Stranger, StrangerSession } from "@/lib/types";

interface Props {
  stranger: Stranger | null;
  session: StrangerSession | null;
  onAdvance: () => void;
}

export default function ChatPanel({ stranger, session, onAdvance }: Props) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  // 自动滚到底
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [session?.turns.length, stranger?.stranger_id]);

  if (!stranger) {
    return (
      <section className="flex flex-col items-center justify-center bg-slate-50 text-sm text-slate-400">
        请从左栏选一个陌生人开始演示
      </section>
    );
  }

  const intentTags = session?.lastResponse?.intent_tags?.length
    ? session.lastResponse.intent_tags
    : stranger.expected_intent;
  const route = deriveRoute(intentTags);
  const tag = primaryIntent(intentTags) ?? "未分诊";
  const color = routeColor(route);
  const total = stranger.script.length;
  const delivered = (session?.currentStep ?? -1) + 1; // 1-based 已发条数
  const finished = delivered >= total;

  return (
    <section className="flex min-h-0 flex-col bg-slate-50">
      {/* header */}
      <div className="flex shrink-0 items-center gap-3 border-b border-slate-200 bg-white px-5 py-3">
        <span className="text-2xl">{avatarFor(stranger)}</span>
        <div className="flex-1">
          <div className="font-semibold">{stranger.name}</div>
          <div className="mt-0.5 text-xs">
            <span
              className={cn(
                "inline-block rounded px-1.5 py-0.5 text-[10px]",
                color.badgeClass,
              )}
            >
              {tag} · {color.label}
            </span>
            <span className="ml-2 text-slate-400">
              stranger_id={stranger.stranger_id}
            </span>
          </div>
        </div>
      </div>

      {/* messages */}
      <div
        ref={scrollRef}
        className="scrollbar-thin flex-1 space-y-3 overflow-y-auto p-5"
      >
        {session?.turns.length ? (
          session.turns.map((turn, i) => (
            <Bubble
              key={i}
              from={turn.from}
              text={turn.text}
              step={turn.step}
              isAi={turn.isAi}
              avatar={avatarFor(stranger)}
            />
          ))
        ) : (
          <EmptyHint />
        )}
        {session?.inFlight ? <ThinkingBubble /> : null}
        {session?.error ? (
          <div className="rounded-md border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            <div className="font-semibold">/process_message 失败</div>
            <div className="mt-1 break-all">{session.error}</div>
          </div>
        ) : null}
      </div>

      {/* footer: advance button */}
      <div className="flex shrink-0 items-center justify-between border-t border-slate-200 bg-white px-4 py-3">
        <span className="text-xs text-slate-500">
          脚本进度 {delivered}/{total}
          {finished ? " · 已完结" : ""}
        </span>
        <button
          onClick={onAdvance}
          disabled={finished || session?.inFlight}
          className={cn(
            "flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-700 active:bg-slate-800",
            "disabled:cursor-not-allowed disabled:bg-slate-300",
          )}
        >
          {session?.inFlight ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              处理中…
            </>
          ) : (
            <>
              <ChevronRight className="h-4 w-4" />
              推进下一句
            </>
          )}
        </button>
      </div>
    </section>
  );
}

function Bubble({
  from,
  text,
  step,
  isAi,
  avatar,
}: {
  from: string;
  text: string;
  step?: number;
  isAi?: boolean;
  avatar: string;
}) {
  if (isAi) {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[75%] flex-row-reverse items-end gap-2">
          <span className="text-xl">🤖</span>
          <div className="rounded-2xl rounded-br-sm border border-dashed border-slate-400 bg-slate-200 px-4 py-2 text-slate-700">
            <div className="text-sm">{text || "(γ 选择不回复)"}</div>
            <div className="mt-1 text-[10px] text-slate-500">
              γ AI 已代答 · 人设档案约束
            </div>
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="flex max-w-[75%] items-end gap-2">
      <span className="text-xl">{avatar}</span>
      <div className="rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-2 shadow-sm">
        <div className="text-sm">{text}</div>
        {step ? (
          <div className="mt-1 text-[10px] text-slate-400">
            {from} · 第 {step} 句
          </div>
        ) : null}
      </div>
    </div>
  );
}

function ThinkingBubble() {
  return (
    <div className="flex max-w-[75%] items-end gap-2">
      <span className="text-xl">🛡️</span>
      <div className="rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-2 shadow-sm">
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <Loader2 className="h-3 w-3 animate-spin" />
          β supervisor 分诊 → 路由到 specialist…
        </div>
      </div>
    </div>
  );
}

function EmptyHint() {
  return (
    <div className="rounded-md border border-dashed border-slate-300 bg-white p-4 text-xs text-slate-500">
      点 <span className="font-mono">▶ 推进下一句</span>{" "}
      把脚本第 1 句喂入 backend，
      <code className="mx-1 rounded bg-slate-100 px-1">/process_message</code>{" "}
      返回的分诊结果与剧本判定将在右栏显示。脚本预置不让 LLM 实时编台词
      (development_guide §6.3).
    </div>
  );
}
