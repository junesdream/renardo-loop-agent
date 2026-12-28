import DemoVideo from "@/components/DemoVideo";
import Footer from "@/components/Footer";
import Hero from "@/components/Hero";
import HowItWorks from "@/components/HowItWorks";
import Loops from "@/components/Loops";
import ProjectFacts from "@/components/ProjectFacts";

export default function Home() {
  return (
    <>
      <main className="mx-auto max-w-5xl px-5">
        <Hero />
        <DemoVideo />
        <Loops />
        <HowItWorks />
        <ProjectFacts />
      </main>
      <Footer />
    </>
  );
}
