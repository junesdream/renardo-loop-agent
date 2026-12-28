import { footer } from "@/data/content";

export default function Footer() {
  return (
    <footer className="mt-10 pb-10 text-center text-sm text-zinc-500">
      <div className="rainbow mx-auto mb-8 h-px max-w-5xl opacity-60" />
      <p className="font-semibold text-zinc-300">{footer.madeBy}</p>
      <p className="mt-1">{footer.copyright}</p>
    </footer>
  );
}
