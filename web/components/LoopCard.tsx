import { codeToHtml } from "shiki";
import type { Loop } from "@/data/loops";
import { publicFileExists } from "@/lib/media";

/** Server component: the code is highlighted at build time, no JavaScript is shipped for it. */
export default async function LoopCard({ loop }: { loop: Loop }) {
  const html = await codeToHtml(loop.code, { lang: "python", theme: "synthwave-84" });

  return (
    <article className="flex min-w-0 flex-col rounded-2xl border border-white/10 bg-zinc-950 p-5 transition hover:border-neon-cyan/50">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xl font-semibold">{loop.style}</h3>
        <span className="rounded-full border border-neon-green/50 px-3 py-1 text-xs font-semibold text-neon-green">
          {loop.bpm} BPM
        </span>
      </div>
      {loop.placeholder && (
        <p className="mt-3 self-start rounded-md border border-dashed border-neon-yellow/60 px-2 py-1 text-xs text-neon-yellow">
          Placeholder example
        </p>
      )}
      <p className="mt-3 text-sm text-zinc-300">
        <span className="text-zinc-500">Prompt: </span>“{loop.prompt}”
      </p>
      <div
        className="code mt-4 grow overflow-hidden rounded-xl border border-white/10 [&_pre]:h-full"
        dangerouslySetInnerHTML={{ __html: html }}
      />
      <div className="mt-4">
        {publicFileExists(loop.audio) ? (
          <audio
            className="w-full"
            src={loop.audio}
            controls
            preload="metadata"
            aria-label={`${loop.style} loop`}
          />
        ) : (
          <p className="rounded-xl border border-dashed border-white/15 px-4 py-3 text-center text-sm text-zinc-500">
            Audio coming soon
          </p>
        )}
      </div>
    </article>
  );
}
