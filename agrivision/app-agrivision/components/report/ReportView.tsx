/* eslint-disable @next/next/no-img-element -- private photos served by the backend, already small */
import type { AnalysisView, Risk } from "@/lib/api";
import { photoUrl } from "@/lib/api";
import { CROP_LIST } from "@/lib/crops";
import { NewAnalysis } from "./AnalysisPage";
import PhotoTable from "./PhotoTable";
import { diseaseName, names, percent } from "./words";

const LOOK: Record<Risk, string> = {
  high: "bg-red-700 text-white",
  medium: "bg-amber-200 text-amber-950",
  uncertain: "bg-gray-300 text-gray-900",
  low: "bg-green-200 text-green-950",
};

export default function ReportView({ token, view }: { token: string; view: AnalysisView }) {
  const summary = view.summary!;
  const report = view.report!;
  const risk = view.risk ?? "uncertain";
  const title = {
    high: `High risk: ${names(summary.alerts)} found`,
    medium: `Medium risk: ${names(summary.diseases)} found`,
    uncertain: "No clear result",
    low: summary.uncertain ? "Low risk: no disease found in the clear photos" : "Low risk: no disease found",
  }[risk];
  const kept = view.photos.filter((photo) => photo.image);
  const again = view.photos.filter((photo) => photo.check_again);
  const totals = [["Healthy", summary.healthy], ["Diseased", summary.diseased], ["Unclear", summary.uncertain],
    ["Refused", summary.refused]] as const;

  return (
    <article className="space-y-10">
      <header>
        <div role={risk === "high" ? "alert" : undefined} className={`rounded-2xl p-5 ${LOOK[risk]}`}>
          <h1 className="text-2xl font-semibold text-balance">{title}</h1>
        </div>
        {view.email === "sent" && <p className="mt-3 text-sm">We also sent this report to you by email.</p>}
        {(view.email === "pending" || view.email === "failed") && (
          <p className="mt-3 text-sm font-medium text-red-700">
            We could not email this alert to you. Save the link of this page to find it again.
          </p>
        )}
        <dl className="mt-4 grid grid-cols-4 rounded-2xl border border-gray-500/30 py-3 text-center">
          {totals.map(([label, count]) => (
            <div key={label} className="flex flex-col-reverse">
              <dt className="text-[13px] text-gray-600">{label}</dt>
              <dd className="text-2xl font-semibold tabular-nums">{count}</dd>
            </div>
          ))}
        </dl>
      </header>

      {kept.length > 0 && (
        <section>
          <h2 className="text-lg font-semibold">High-risk photos</h2>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
            {kept.map((photo) => (
              <figure key={photo.id} className="overflow-hidden rounded-2xl border border-gray-500/30">
                {photo.image === "available" ? (
                  <img src={photoUrl(token, photo.id)} alt={diseaseName(photo)} loading="lazy"
                    className="aspect-square w-full object-cover" />
                ) : (
                  <p className="flex aspect-square items-center justify-center bg-black/5 text-sm text-gray-600">Photo expired</p>
                )}
                <figcaption className="p-3 text-sm">
                  <strong className="block font-semibold">{diseaseName(photo)}</strong>
                  {percent(photo.confidence ?? 0)} sure
                </figcaption>
              </figure>
            ))}
          </div>
          <p className="mt-2 text-[13px] text-gray-600">These photos are deleted after 30 days.</p>
        </section>
      )}

      {again.length > 0 && (
        <section aria-labelledby="again" className="rounded-2xl border border-amber-600/50 bg-amber-50 p-5">
          <h2 id="again" className="text-lg font-semibold">Check these again</h2>
          <p className="mt-1 text-sm">These photos are unclear, but a serious disease is possible. Take new ones, close up and in daylight.</p>
          <ul className="mt-3 space-y-1 text-sm">
            {again.map((photo) => (
              <li key={photo.id} className="break-words">{photo.filename}: possibly {diseaseName(photo)}</li>
            ))}
          </ul>
        </section>
      )}

      <section className="max-w-prose">
        <h2 className="text-lg font-semibold">What this means</h2>
        <p className="mt-2">{report.explanation}</p>
        <h2 className="mt-6 text-lg font-semibold">What to do next</h2>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {report.next_steps.map((step) => <li key={step}>{step}</li>)}
        </ul>
        <p className="mt-6 text-sm text-gray-600">This is an aid, not an expert diagnosis. It is only valid for {CROP_LIST}.</p>
      </section>

      <section>
        <h2 className="text-lg font-semibold">All photos ({summary.total})</h2>
        <PhotoTable photos={view.photos} />
      </section>

      <footer className="border-t border-gray-500/30 pt-4 text-[13px] text-gray-600">
        <p>{new Date(view.created_at).toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" })}</p>
        <p>Model version {view.model_version}</p>
        <p>This link is private. Anyone who has it can see this report.</p>
        <NewAnalysis />
      </footer>
    </article>
  );
}
