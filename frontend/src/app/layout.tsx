import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TIN — Talent Intelligence Network",
  description:
    "AI-powered candidate ranking engine. Rank candidates against job descriptions using BGE embeddings, FAISS, cross-encoders, and multi-signal scoring.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
