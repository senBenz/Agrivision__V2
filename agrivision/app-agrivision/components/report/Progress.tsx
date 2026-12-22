import type { AnalysisView } from "@/lib/api";

export default function Progress({ view }: { view: AnalysisView }) {
  const { state, done, total } = view;
  const title = { uploading: "Waiting for photos", queued: "Your photos are in the queue" }[state as string]
    ?? (done < total ? "Looking at your photos" : "Writing your report");
  return (
    <section className="mx-auto mt-16 max-w-md text-center">
      <h1 className="text-2xl font-semibold">{title}</h1>
      <div role="progressbar" aria-label="Photos analysed" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done}
        className="mt-6 h-3 overflow-hidden rounded-full bg-black/10">
        <div className="h-full rounded-full bg-green-600 transition-[width] duration-500"
          style={{ width: `${total ? (done / total) * 100 : 0}%` }} />
      </div>
      <p className="mt-3 text-sm">{done} of {total} photos</p>
      <p className="mt-6 text-sm text-gray-600">You can close this page. Keep its link to come back to your report.</p>
    </section>
  );
}
