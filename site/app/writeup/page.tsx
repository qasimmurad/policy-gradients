import type { Metadata } from "next";

import { Markdown } from "@/components/Markdown";
import { loadWriteup } from "@/lib/content";

export const metadata: Metadata = {
  title: "Write-up",
};

export default function WriteupPage() {
  const writeup = loadWriteup();
  if (writeup === null) {
    return <p className="text-muted">No write-up yet.</p>;
  }
  return (
    <article className="writeup">
      <Markdown>{writeup}</Markdown>
    </article>
  );
}
