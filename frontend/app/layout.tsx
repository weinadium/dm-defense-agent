import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DM Defense Agent · 三栏防御助手",
  description:
    "陌生社交防御 Agent (Soul/探探) 同构镜像 — β 分诊 + δ 反诈专家 + γ 代答助理",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="zh-CN">
      <body className="bg-slate-50 text-slate-900">{children}</body>
    </html>
  );
}
