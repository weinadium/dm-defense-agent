"use client";

import { fmt } from "@/lib/utils";
import type { Stranger, StrangerSession } from "@/lib/types";

export default function DebugPanel({
  stranger,
  session,
}: {
  stranger: Stranger;
  session: StrangerSession | null;
}) {
  const res = session?.lastResponse;

  return (
    <div className="space-y-4 p-5">
      <div>
        <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-500">
          ⚙ 调试模式
        </div>
        <div className="text-sm font-semibold text-slate-900">
          LangGraph 执行轨迹
        </div>
        <div className="mt-1 text-xs text-slate-500">
          stranger_id={stranger.stranger_id} · 步进{" "}
          {(session?.currentStep ?? -1) + 1}/{stranger.script.length}
        </div>
      </div>

      <div className="space-y-3 rounded-md bg-slate-900 p-3 font-mono text-xs text-green-400">
        <Section title="📊 LLM 自评 confidence">
          {res?.intent_confidence && Object.keys(res.intent_confidence).length
            ? <Pre>{JSON.stringify(res.intent_confidence, null, 2)}</Pre>
            : <Empty text="(未推进 / supervisor 未返回 confidence)" />}
        </Section>

        <Section title="🏷️ tags">
          <Pre>
            {`behavior_tags = ${JSON.stringify(res?.behavior_tags ?? [])}\nintent_tags   = ${JSON.stringify(res?.intent_tags ?? [])}\nroute         = "${res?.route ?? "—"}"`}
          </Pre>
        </Section>

        <Section title={`🔍 RAG 召回 (top-${res?.rag_recall?.length ?? 0})`}>
          {res?.rag_recall?.length ? (
            <Pre>
              {res.rag_recall
                .map((r) => {
                  const sim = r.score ?? null;
                  return `${r.fp_id}  sim=${fmt(sim)}  scene=${r.scene_id ?? "—"}\n  "${r.text}"`;
                })
                .join("\n")}
            </Pre>
          ) : (
            <Empty text="(non-RAG 路径 / 无指纹召回)" />
          )}
        </Section>

        <Section title="🔧 工具调用日志 tool_calls">
          {res?.tool_calls?.length ? (
            <Pre>
              {res.tool_calls
                .map((t, i) => {
                  const name = t.node ?? t.name ?? `step${i}`;
                  const args = t.args ? JSON.stringify(t.args) : "";
                  const out =
                    t.result !== undefined
                      ? typeof t.result === "string"
                        ? t.result
                        : JSON.stringify(t.result).slice(0, 200)
                      : t.result_count !== undefined
                        ? `${t.result_count} hits`
                        : "";
                  const lat =
                    t.latency_ms !== undefined ? ` (${t.latency_ms}ms)` : "";
                  return `→ ${name}${lat}\n  args:   ${args}\n  result: ${out}`;
                })
                .join("\n\n")}
            </Pre>
          ) : (
            <Empty text="(未推进 / 无工具调用)" />
          )}
        </Section>

        <Section title="💭 rationale">
          {res?.rationale && Object.keys(res.rationale).length ? (
            <Pre>
              {Object.entries(res.rationale)
                .map(([k, v]) => `${k}: ${v}`)
                .join("\n")}
            </Pre>
          ) : (
            <Empty text="(未推进 / 无 rationale)" />
          )}
        </Section>

        <Section title="📦 scenario_match snapshot">
          {res?.scenario_match ? (
            <Pre>{JSON.stringify(res.scenario_match, null, 2)}</Pre>
          ) : (
            <Empty text="(无剧本命中)" />
          )}
        </Section>

        <Section title="📦 evidence_chain snapshot">
          {res?.evidence_chain?.length ? (
            <Pre>{JSON.stringify(res.evidence_chain, null, 2)}</Pre>
          ) : (
            <Empty text="(空)" />
          )}
        </Section>
      </div>

      {session?.error ? (
        <div className="rounded-md border border-red-200 bg-red-50 p-3 text-xs text-red-700">
          <div className="font-semibold">backend error</div>
          <div className="mt-1 break-all">{session.error}</div>
        </div>
      ) : null}
    </div>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <div className="text-yellow-300">{title}</div>
      <div className="mt-1">{children}</div>
    </div>
  );
}

function Pre({ children }: { children: React.ReactNode }) {
  return <pre className="whitespace-pre-wrap break-all">{children}</pre>;
}

function Empty({ text }: { text: string }) {
  return <div className="italic text-slate-500">{text}</div>;
}
