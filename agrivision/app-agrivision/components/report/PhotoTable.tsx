import type { PhotoView } from "@/lib/api";
import { diseaseName, percent } from "./words";

function Result({ photo }: { photo: PhotoView }) {
  if (photo.refused_reason) return <span className="text-gray-600">Refused: {photo.refused_reason}</span>;
  if (photo.status === "uncertain") {
    return (
      <>
        Unclear. Take another photo.
        {photo.disease && <span className="block text-gray-600">Possibly {diseaseName(photo)}</span>}
      </>
    );
  }
  if (photo.status === "diseased") return <strong className="font-semibold text-red-800">{diseaseName(photo)}</strong>;
  return <>{photo.crop}, healthy</>;
}

export default function PhotoTable({ photos }: { photos: PhotoView[] }) {
  return (
    <table className="mt-3 w-full table-fixed text-left text-sm">
      <thead className="text-gray-600">
        <tr className="border-b border-gray-500/30">
          <th className="w-[35%] py-2 font-normal">Photo</th>
          <th className="py-2 font-normal">Result</th>
          <th className="w-16 py-2 text-right font-normal">Sure</th>
        </tr>
      </thead>
      <tbody>
        {photos.map((photo) => (
          <tr key={photo.id} className="border-b border-gray-500/15 align-top">
            <td className="truncate py-2 pr-3" title={photo.filename}>{photo.filename}</td>
            <td className="py-2 pr-2">
              <Result photo={photo} />
            </td>
            <td className="py-2 text-right tabular-nums">{photo.confidence !== null && percent(photo.confidence)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
