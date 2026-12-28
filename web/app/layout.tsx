import type { Metadata } from "next";
import "./globals.css";
import { hero } from "@/data/content";

export const metadata: Metadata = {
  title: hero.title,
  description: hero.tagline,
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
