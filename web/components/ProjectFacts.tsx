import Section from "@/components/Section";
import { challenges, techStack } from "@/data/content";

export default function ProjectFacts() {
  return (
    <>
      <Section id="stack" title={techStack.title}>
        <dl className="grid gap-4 sm:grid-cols-2">
          {techStack.items.map((item) => (
            <div key={item.name} className="rounded-xl border border-white/10 bg-zinc-950 p-4">
              <dt className="font-semibold text-neon-cyan">{item.name}</dt>
              <dd className="mt-1 text-sm text-zinc-400">{item.text}</dd>
            </div>
          ))}
        </dl>
      </Section>
      <Section id="challenges" title={challenges.title}>
        <ul className="space-y-6">
          {challenges.items.map((item) => (
            <li key={item.name} className="border-l-2 border-neon-pink/60 pl-4">
              <h3 className="font-semibold">{item.name}</h3>
              <p className="mt-1 text-sm text-zinc-400">{item.text}</p>
            </li>
          ))}
        </ul>
      </Section>
    </>
  );
}
