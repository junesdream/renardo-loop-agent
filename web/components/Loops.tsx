import LoopCard from "@/components/LoopCard";
import Section from "@/components/Section";
import { loopsSection } from "@/data/content";
import { loops } from "@/data/loops";

export default function Loops() {
  return (
    <Section id="loops" title={loopsSection.title} intro={loopsSection.intro}>
      <div className="grid gap-5 md:grid-cols-2">
        {loops.map((loop) => (
          <LoopCard key={loop.audio} loop={loop} />
        ))}
      </div>
    </Section>
  );
}
