import { Check, LoaderCircle, X } from "lucide-react";

export type Item = {
  id: number;
  file: File;
  state: "ready" | "sending" | "added" | "refused" | "failed";
  reason?: string;
};

export default function PhotoList({ items, busy, onRemove }: {
  items: Item[];
  busy: boolean;
  onRemove: (id: number) => void;
}) {
  return (
    <ul className="max-h-72 divide-y divide-gray-500/20 overflow-y-auto rounded-2xl border border-gray-500/30">
      {items.map(({ id, file, state, reason }) => (
        <li key={id} className="flex items-center gap-3 px-3 py-1 text-[13px]">
          <div className="min-w-0 flex-1 py-1">
            <p className="truncate">{file.name}</p>
            {state === "refused" && <p className="text-red-700">{reason}</p>}
            {state === "failed" && <p className="text-red-700">Not sent</p>}
          </div>
          {state === "sending" && <LoaderCircle size={16} aria-label="Sending" className="animate-spin" />}
          {state === "added" && <Check size={16} aria-label="Sent" className="text-green-700" />}
          {!busy && state !== "added" && (
            <button type="button" aria-label={`Remove ${file.name}`} onClick={() => onRemove(id)}
              className="-mr-2 flex size-10 shrink-0 items-center justify-center rounded-lg hover:bg-black/5">
              <X size={16} />
            </button>
          )}
        </li>
      ))}
    </ul>
  );
}
