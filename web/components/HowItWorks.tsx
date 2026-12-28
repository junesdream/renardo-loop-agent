import Section from "@/components/Section";
import { howItWorks } from "@/data/content";

const colors = [
  "border-neon-pink/60 text-neon-pink",
  "border-neon-orange/60 text-neon-orange",
  "border-neon-green/60 text-neon-green",
  "border-neon-cyan/60 text-neon-cyan",
  "border-neon-violet/60 text-neon-violet",
];

export default function HowItWorks() {
  return (
    <Section id="how" title={howItWorks.title}>
      <ol className="flex flex-col gap-2 lg:flex-row lg:items-stretch">
        {howItWorks.steps.map((step, i) => (
          <li key={step.name} className="flex flex-col items-center gap-2 lg:flex-1 lg:flex-row">
            <div className={`w-full self-stretch rounded-xl border bg-zinc-950 p-4 ${colors[i % colors.length]}`}>
              <h3 className="font-semibold">{step.name}</h3>
              <p className="mt-2 text-sm text-zinc-400">{step.text}</p>
            </div>
            {i < howItWorks.steps.length - 1 && (
              <span aria-hidden className="rotate-90 text-zinc-600 lg:rotate-0">
                →
              </span>
            )}
          </li>
        ))}
      </ol>
    </Section>
  );
}
