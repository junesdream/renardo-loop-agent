type Props = {
  id: string;
  title: string;
  intro?: string;
  children: React.ReactNode;
};

export default function Section({ id, title, intro, children }: Props) {
  return (
    <section id={id} className="py-14 sm:py-20">
      <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h2>
      <div className="rainbow mt-3 h-1 w-16 rounded-full" />
      {intro && <p className="mt-4 max-w-2xl text-zinc-400">{intro}</p>}
      <div className="mt-8">{children}</div>
    </section>
  );
}
