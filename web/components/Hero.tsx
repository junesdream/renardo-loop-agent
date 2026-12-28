import { hero } from "@/data/content";

export default function Hero() {
  return (
    <header className="pt-20 pb-6 text-center sm:pt-32">
      <h1 className="rainbow bg-clip-text text-4xl font-extrabold tracking-tight text-transparent sm:text-6xl">
        {hero.title}
      </h1>
      <p className="mx-auto mt-6 max-w-2xl text-lg text-zinc-300">{hero.tagline}</p>
      <a
        href={hero.repoUrl}
        target="_blank"
        rel="noopener noreferrer"
        className="rainbow mt-9 inline-block rounded-full p-[2px] shadow-[0_0_30px_-6px_var(--color-neon-violet)] transition hover:shadow-[0_0_40px_-4px_var(--color-neon-pink)] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-neon-cyan"
      >
        <span className="block rounded-full bg-black px-7 py-3 font-semibold">{hero.repoLabel}</span>
      </a>
    </header>
  );
}
