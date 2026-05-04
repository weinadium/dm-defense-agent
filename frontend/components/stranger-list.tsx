"use client";

import {
  avatarFor,
  cn,
  deriveRoute,
  primaryIntent,
  routeColor,
  sortByRoute,
} from "@/lib/utils";
import type { Stranger, StrangerSession, Route } from "@/lib/types";

interface Props {
  strangers: Stranger[];
  sessions: Record<string, StrangerSession>;
  selectedId: string | null;
  onSelect: (id: string) => void;
}

interface Row extends Stranger {
  route: Route;
  primaryTag: string;
  unread: number;
}

export default function StrangerList(props: Props) {
  const rows: Row[] = props.strangers.map((s) => {
    const sess = props.sessions[s.stranger_id];
    // 已交互过 → 用 backend 返回的 intent_tags 推 route + 主标签
    // 未交互 → 落到 expected_intent (用作 demo 起步色, 文档明确写"未跑过"标识)
    const intentTags = sess?.lastResponse?.intent_tags?.length
      ? sess.lastResponse.intent_tags
      : s.expected_intent;
    const route = deriveRoute(intentTags);
    const primaryTag = primaryIntent(intentTags) ?? "未分诊";
    // 未读数 = 脚本剩余条数 (mockup 视觉约定)
    const stepDelivered = sess?.currentStep ?? -1;
    const unread = Math.max(0, s.script.length - (stepDelivered + 1));
    return { ...s, route, primaryTag, unread };
  });

  const sorted = sortByRoute(rows);

  const total = props.strangers.length;
  const alertCount = rows.filter((r) => r.route === "alert").length;
  const managedCount = rows.filter((r) => r.route === "managed").length;
  const humanCount = total - alertCount - managedCount;

  return (
    <aside className="scrollbar-thin overflow-y-auto border-r border-slate-200 bg-white">
      <div className="sticky top-0 z-10 border-b border-slate-200 bg-white px-4 py-3">
        <div className="text-sm font-semibold text-slate-900">
          陌生人列表{" "}
          <span className="text-xs font-normal text-slate-400">
            ({total} 个)
          </span>
        </div>
        <div className="mt-1 flex items-center gap-3 text-xs text-slate-500">
          <span>🟥 {alertCount}</span>
          <span>🟨 {managedCount}</span>
          <span>🟩 {humanCount}</span>
        </div>
      </div>
      {total === 0 ? (
        <div className="px-4 py-8 text-center text-xs text-slate-400">
          (loading…)
        </div>
      ) : (
        <ul className="divide-y divide-slate-100">
          {sorted.map((r) => (
            <Item
              key={r.stranger_id}
              row={r}
              selected={r.stranger_id === props.selectedId}
              hasInteracted={
                (props.sessions[r.stranger_id]?.currentStep ?? -1) >= 0
              }
              onClick={() => props.onSelect(r.stranger_id)}
            />
          ))}
        </ul>
      )}
    </aside>
  );
}

function Item({
  row,
  selected,
  hasInteracted,
  onClick,
}: {
  row: Row;
  selected: boolean;
  hasInteracted: boolean;
  onClick: () => void;
}) {
  const c = routeColor(row.route);
  const showPulse = row.route === "alert" && row.unread > 0;
  return (
    <li
      onClick={onClick}
      className={cn(
        "cursor-pointer border-l-4 px-4 py-3 transition hover:bg-slate-50",
        selected
          ? "border-slate-900 bg-slate-100"
          : "border-transparent",
      )}
    >
      <div className="flex items-center gap-3">
        <span className="text-2xl">{avatarFor(row)}</span>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-sm font-medium">
              {c.dot} {row.name}
            </span>
            {row.unread > 0 ? (
              <span
                className={cn(
                  "ml-auto inline-flex h-5 min-w-[20px] items-center justify-center rounded-full px-1.5 text-[10px] font-semibold text-white",
                  row.route === "alert"
                    ? "bg-red-500"
                    : row.route === "managed"
                      ? "bg-amber-500"
                      : "bg-slate-400",
                  showPulse && "pulse-red",
                )}
              >
                {row.unread}
              </span>
            ) : null}
          </div>
          <div className="mt-1 flex items-center gap-1">
            <span
              className={cn(
                "inline-block rounded px-1.5 py-0.5 text-[10px]",
                c.badgeClass,
              )}
            >
              {row.primaryTag}
            </span>
            {!hasInteracted ? (
              <span className="text-[10px] text-slate-400">· 待分诊</span>
            ) : null}
          </div>
        </div>
      </div>
    </li>
  );
}
