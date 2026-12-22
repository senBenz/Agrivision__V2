"use client";

import Link from "next/link";
import { type ReactNode, useEffect, useState } from "react";
import { type AnalysisView, ApiError, getAnalysis } from "@/lib/api";
import Progress from "./Progress";
import ReportView from "./ReportView";

const POLL_MS = 2000;

export default function AnalysisPage({ token }: { token: string }) {
  const [view, setView] = useState<AnalysisView | null>(null);
  const [missing, setMissing] = useState(false);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let stopped = false;
    async function poll() {
      try {
        const latest = await getAnalysis(token);
        if (stopped) return;
        setView(latest);
        setOffline(false);
        if (latest.state === "done" || latest.state === "failed") return;
      } catch (error) {
        if (stopped) return;
        if (error instanceof ApiError && error.status === 404) return setMissing(true);
        setOffline(true);
      }
      timer = setTimeout(poll, POLL_MS);
    }
    poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [token]);

  if (missing) return <Problem title="Analysis not found">Check that the link is complete.</Problem>;
  if (view?.state === "failed") return <Problem title="No report this time">{view.error}</Problem>;
  if (view?.state === "done" && view.summary && view.report) return <ReportView token={token} view={view} />;
  return (
    <>
      {view && <Progress view={view} />}
      {offline && <p role="status" className="mt-6 text-center text-sm text-red-700">Connection lost. Trying again…</p>}
    </>
  );
}

function Problem({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mx-auto mt-16 max-w-md text-center">
      <h1 className="text-2xl font-semibold">{title}</h1>
      <p className="mt-3">{children}</p>
      <NewAnalysis />
    </section>
  );
}

export function NewAnalysis() {
  return (
    <Link href="/#upload" className="mt-8 inline-block rounded-xl bg-black px-6 py-3 text-sm font-medium text-white">
      Start a new analysis
    </Link>
  );
}
