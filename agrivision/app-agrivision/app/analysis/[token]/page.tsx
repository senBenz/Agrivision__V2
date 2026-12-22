import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import AnalysisPage from "@/components/report/AnalysisPage";

export const metadata: Metadata = {
  title: "Your report | AgriVision AI",
  robots: { index: false, follow: false },
  referrer: "no-referrer", // the address of this page is the key to the report
};

export default function Page({ params }: PageProps<"/analysis/[token]">) {
  return (
    <>
      <header className="px-4 py-4">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <Link href="/"><img width={120} src="/logo_black.png" alt="AgriVision AI, home" /></Link>
      </header>
      <main className="mx-auto w-full max-w-3xl px-4 pt-4 pb-16">
        <Suspense>{params.then(({ token }) => <AnalysisPage token={token} />)}</Suspense>
      </main>
    </>
  );
}
