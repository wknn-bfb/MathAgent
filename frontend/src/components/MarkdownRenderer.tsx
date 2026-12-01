"use client";

import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

/**
 * Convert \(...\) and \[...\] outside fenced code blocks into $...$ / $$...$$
 * so remark-math + rehype-katex renders LaTeX uniformly.
 */
export function normalizeLatexDelimiters(md: string): string {
  if (!md) return "";
  const parts = md.split(/(```[\s\S]*?```)/g);
  return parts
    .map((segment, idx) => {
      if (idx % 2 === 1) return segment;
      return segment
        .replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner) => `\n$$\n${inner.trim()}\n$$\n`)
        .replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner) => `$${inner.trim()}$`);
    })
    .join("");
}

export default function MarkdownRenderer({
  content,
  className = "",
}: {
  content: string;
  className?: string;
}) {
  const normalized = normalizeLatexDelimiters(content);
  return (
    <div className={`math-prose text-sm text-slate-800 ${className}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
}
