// All page texts except the loop cards (those are in loops.ts).
// Tech stack and challenges only state what README.md and docs/decisions.md document.

export const hero = {
  title: "Renardo Loop Agent",
  tagline:
    "An AI co-composer for techno live coding: describe a loop, and the agent writes Renardo code, checks it, lets you preview it and improves it from your feedback.",
  repoUrl: "https://github.com/junesdream/renardo-loop-agent",
  repoLabel: "View on GitHub",
};

export const video = {
  title: "Demo video",
  src: "/demo.mp4",
  placeholder: "Demo video coming soon",
};

export const loopsSection = {
  title: "Listen to the loops",
  intro:
    "Placeholder examples: the code comes from the project's auditioned sound library; the prompts are illustrative and are not recorded agent runs.",
};

export const howItWorks = {
  title: "How it works",
  steps: [
    { name: "Prompt", text: "You describe a loop or a whole track." },
    {
      name: "Agent (LangGraph + RAG)",
      text: "Searches the sound library, the Renardo tutorials and your kept loops, then writes the code.",
    },
    {
      name: "Code validation",
      text: "A static AST check runs before anything can play; errors go back to the agent.",
    },
    { name: "Human approval", text: "You preview the loop, then keep it or reject it with a comment." },
    { name: "Sound", text: "Renardo plays the code through SuperCollider." },
  ],
};

export const techStack = {
  title: "Tech stack",
  items: [
    { name: "Python 3.12 + uv", text: "Language and package management." },
    { name: "LangGraph", text: "Agent graph: ReAct for loops, Plan-and-Execute for arrangements." },
    { name: "Chroma", text: "Vector database for retrieval over sounds, tutorials and kept loops." },
    { name: "OpenRouter", text: "Chat and embedding models behind one API." },
    { name: "Renardo + SuperCollider", text: "Live-coding library (1.0.0a22, alpha) and sound engine." },
    { name: "Streamlit + CLI", text: "The two user interfaces on a shared session module." },
    { name: "FastAPI", text: "v2 API layer for auth, sessions, loop and arrangement mode." },
    { name: "SQLite", text: "Sessions and long-term memory." },
    { name: "LangSmith + DeepEval", text: "Optional tracing and GEval benchmark." },
  ],
};

export const challenges = {
  title: "Challenges",
  items: [
    {
      name: "General LLMs barely know Renardo",
      text: "They invent synths and functions that only fail when the code plays. The agent builds from auditioned snippets (187 auditioned by ear, 183 kept) and validates every proposal.",
    },
    {
      name: "Prompt rules are not guarantees",
      text: "Asked to make the bass darker, both benchmarked models also changed the kick. A modification policy in code now restores untargeted players if a retry hint does not help.",
    },
    {
      name: "Running generated code safely",
      text: "The first code guard still allowed Renardo server calls that could make SuperCollider run a file. Listing the whole runtime namespace led to a wider blocklist. It is static validation, not a sandbox.",
    },
    {
      name: "Mocks can hide bugs",
      text: "A requested tempo showed on screen while Renardo kept playing at 120 BPM. The test fake returned more data than the real function, which hid a missing value.",
    },
  ],
};

export const footer = {
  madeBy: "Made by Rainbow Dev",
  copyright: "© 2026 June. All rights reserved.",
};
