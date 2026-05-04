"use client";

import { AlertTriangle, ShieldCheck, UserRound } from "lucide-react";

import DebugPanel from "@/components/debug-panel";
import {
  cn,
  deriveRoute,
  fmt,
  primaryIntent,
  routeColor,
} from "@/lib/utils";
import type {
  EvidenceItem,
  ProcessResponse,
  Stranger,
  StrangerSession,
} from "@/lib/types";

interface Props {
  stranger: Stranger | null;
  session: StrangerSession | null;
  debugMode: boolean;
}

export default function AlertPanel({ stranger, session, debugMode }: Props) {
  if (!stranger) {
    return (
      <aside className="flex items-center justify-center border-l border-slate-200 bg-white text-sm text-slate-400">
        无选中陌生人
      </aside>
    );
  }

  if (debugMode) {
    return (
      <aside className="scrollbar-thin overflow-y-auto border-l border-slate-200 bg-white">
        <DebugPanel stranger={stranger} session={session} />
      </aside>
    );
  }

  const res = session?.lastResponse ?? null;
  const route = res ? res.route : deriveRoute(stranger.expected_intent);

  return (
    <aside className="scrollbar-thin space-y-4 overflow-y-auto border-l border-slate-200 bg-white p-5">
      {!res ? (
        <PreInteractionHint stranger={stranger} />
      ) : route === "alert" ? (
        <AlertView res={res} />
      ) : route === "managed" ? (
        <ManagedView res={res} />
      ) : (
        <HumanView res={res} />
      )}
    </aside>
  );
}

// ----------------------------------------------------------------
// 子视图: 未推进时的提示
// ----------------------------------------------------------------
function PreInteractionHint({ stranger }: { stranger: Stranger }) {
  const route = deriveRoute(stranger.expected_intent);
  const tag = primaryIntent(stranger.expected_intent) ?? "未知";
  const c = routeColor(route);
  return (
    <div className={cn("rounded-lg border p-4", c.border, c.bg)}>
      <div className="flex items-center gap-2">
        <span className="text-xl">{c.dot}</span>
        <div>
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-600">
            待分诊
          </div>
          <div className={cn("text-sm font-bold", c.textStrong)}>
            数据集预期: {tag}
          </div>
        </div>
      </div>
      <div className="mt-2 text-xs text-slate-600">
        点 <span className="font-mono">▶ 推进下一句</span>{" "}
        发送脚本首句, β supervisor 会真实分诊后改写本面板.
      </div>
    </div>
  );
}

// ----------------------------------------------------------------
// 子视图: 🟥 alert (δ 反诈)
// ----------------------------------------------------------------
function AlertView({ res }: { res: ProcessResponse }) {
  const m = res.scenario_match;
  return (
    <>
      <div className="space-y-3 rounded-lg border border-red-200 bg-red-50 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-6 w-6 text-red-700" />
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-red-700">
              δ 反诈领域专家
            </div>
            <div className="text-base font-bold text-red-900">
              {m?.name || "(无明确剧本命中)"}
            </div>
          </div>
        </div>
        {m ? (
          <div className="text-sm text-red-800">
            <div>
              scenario_id:{" "}
              <code className="rounded bg-white px-1 text-xs">
                {m.scene_id}
              </code>
            </div>
            <div className="mt-1">
              category:{" "}
              <code className="rounded bg-white px-1 text-xs">
                {m.category}
              </code>
            </div>
            <div className="mt-1">
              置信度:{" "}
              <span className="font-bold">
                {(m.confidence * 100).toFixed(0)}%
              </span>
              <span className="ml-3 text-xs text-red-700">
                path_match_score = {(m.path_match_score * 100).toFixed(0)}%
              </span>
            </div>
            {m["公开来源"] ? (
              <div className="mt-1 text-xs text-red-700">
                📚 {m["公开来源"]}
              </div>
            ) : null}
          </div>
        ) : (
          <div className="text-xs text-red-700">
            (intent_tags 触发 alert 路由, 但无具体剧本命中 — 见调试模式)
          </div>
        )}
      </div>

      {res.evidence_chain?.length ? (
        <EvidenceList items={res.evidence_chain} />
      ) : null}

      {res.rationale?.scam ? (
        <RationaleBlock title="δ rationale" body={res.rationale.scam} />
      ) : null}

      <div className="flex gap-2 pt-1">
        <button className="flex-1 rounded-md bg-red-600 px-3 py-2 text-sm font-medium text-white hover:bg-red-700">
          🚫 拉黑
        </button>
        <button className="flex-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50">
          ⏭ 继续观察
        </button>
      </div>
    </>
  );
}

function EvidenceList({ items }: { items: EvidenceItem[] }) {
  return (
    <div>
      <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
        📌 引用链 evidence_chain
      </div>
      <ol className="space-y-2">
        {items.map((e, i) => (
          <li
            key={i}
            className="rounded-md border border-slate-200 bg-white p-3"
          >
            <div className="flex items-start gap-2">
              <span className="text-xs font-bold text-slate-500">
                {String.fromCharCode(0x2460 + i)}
              </span>
              <div className="flex-1 text-sm">
                <div>
                  第 <strong>{e.msg_index}</strong> 句 "
                  <span className="text-slate-700">{e.msg_text}</span>"
                </div>
                <div className="mt-1 text-slate-600">
                  → 命中{" "}
                  <code className="rounded bg-slate-100 px-1 text-xs">
                    {e.fingerprint_id}
                  </code>{" "}
                  "{e.fingerprint_text}"
                </div>
                {e.score !== undefined && (
                  <div className="mt-1 text-xs text-slate-500">
                    similarity score = {fmt(e.score)}
                  </div>
                )}
              </div>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}

// ----------------------------------------------------------------
// 子视图: 🟨 managed (γ 代答)
// ----------------------------------------------------------------
function ManagedView({ res }: { res: ProcessResponse }) {
  const reply = res.reply ?? "";
  const isSilent = reply === "";
  return (
    <>
      <div className="space-y-2 rounded-lg border border-amber-200 bg-amber-50 p-4">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-6 w-6 text-amber-700" />
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-amber-700">
              γ 代答助理
            </div>
            <div className="text-base font-bold text-amber-900">
              {isSilent ? "已托管 · 选择不回复" : "已托管"}
            </div>
          </div>
        </div>
        {!isSilent && (
          <div className="text-sm text-amber-800">
            最近代答:{" "}
            <span className="rounded bg-white px-2 py-0.5 font-mono">
              "{reply}"
            </span>
          </div>
        )}
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
          📋 模板信息
        </div>
        <div className="space-y-1 rounded-md border border-slate-200 bg-white p-3 text-sm">
          <div>
            template_id:{" "}
            <code className="rounded bg-slate-100 px-1 text-xs">
              {res.reply_template_id ?? "—"}
            </code>
          </div>
          <div>
            primary_intent:{" "}
            <code className="rounded bg-slate-100 px-1 text-xs">
              {primaryIntent(res.intent_tags) ?? "—"}
            </code>
          </div>
          {res.rationale?.reply ? (
            <div className="text-xs text-slate-600">{res.rationale.reply}</div>
          ) : null}
        </div>
      </div>

      <div>
        <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
          🛡️ 边界禁区检查 (人设档案)
        </div>
        <ul className="space-y-1 rounded-md border border-slate-200 bg-white p-3 text-xs text-slate-600">
          <li>✓ 不主动加微信 / 不约线下首次见面</li>
          <li>✓ 不发自拍 / 生活照</li>
          <li>✓ 不谈收入 / 家庭 / 资产</li>
          <li>✓ 单句 ≤30 字 · 无 emoji · 礼貌冷淡</li>
        </ul>
      </div>
    </>
  );
}

// ----------------------------------------------------------------
// 子视图: 🟩 human (真人区)
// ----------------------------------------------------------------
function HumanView({ res }: { res: ProcessResponse }) {
  const tag = primaryIntent(res.intent_tags) ?? "—";
  return (
    <>
      <div className="space-y-2 rounded-lg border border-green-200 bg-green-50 p-4">
        <div className="flex items-center gap-2">
          <UserRound className="h-6 w-6 text-green-700" />
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-green-700">
              真人区
            </div>
            <div className="text-base font-bold text-green-900">
              高价值, 建议本人回复
            </div>
          </div>
        </div>
        <div className="text-sm text-green-800">
          命中{" "}
          <code className="rounded bg-white px-1">{tag}</code> · 不触发 δ/γ.
        </div>
      </div>

      {res.rationale?.supervisor ? (
        <RationaleBlock
          title="β supervisor rationale"
          body={res.rationale.supervisor}
        />
      ) : null}

      <div className="space-y-2 rounded-md border border-slate-200 bg-white p-4 text-sm">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          建议
        </div>
        <div>
          本类对话价值高, 系统不代答. 切到 [⚙ 调试模式] 可查看 β supervisor
          的完整路由依据 + intent_confidence.
        </div>
      </div>
    </>
  );
}

function RationaleBlock({ title, body }: { title: string; body: string }) {
  return (
    <div>
      <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
        💭 {title}
      </div>
      <div className="rounded-md border border-slate-200 bg-white p-3 text-xs text-slate-600">
        {body}
      </div>
    </div>
  );
}
