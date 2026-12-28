import Section from "@/components/Section";
import { video } from "@/data/content";
import { publicFileExists } from "@/lib/media";

export default function DemoVideo() {
  return (
    <Section id="demo" title={video.title}>
      <div className="aspect-video overflow-hidden rounded-2xl border border-neon-violet/40 bg-zinc-950 shadow-[0_0_60px_-20px_var(--color-neon-violet)]">
        {publicFileExists(video.src) ? (
          <video className="h-full w-full" src={video.src} controls playsInline preload="metadata" />
        ) : (
          <div className="flex h-full items-center justify-center p-6 text-center text-zinc-500">
            {video.placeholder}
          </div>
        )}
      </div>
    </Section>
  );
}
