import type { Metadata } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";

const plexSans = IBM_Plex_Sans({ subsets: ["latin"], variable: "--font-plex-sans", display: "swap" });
const plexMono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex-mono", display: "swap", preload: false });

export const metadata: Metadata = {
  title: "Cerebra | DICOM model workbench",
  description: "Run the bundled research ONNX model locally on a single DICOM head CT slice.",
};

export const viewport = { themeColor: "#eef3f5", width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="bg-background">
      <body className={`${plexSans.variable} ${plexMono.variable} font-sans`}>{children}</body>
    </html>
  );
}
