import type { NextConfig } from "next";

// Fully static site: `next build` writes plain files to web/out/.
const nextConfig: NextConfig = {
  output: "export",
  // Keeps `next dev` from generating AGENTS.md in this folder.
  agentRules: false,
};

export default nextConfig;
