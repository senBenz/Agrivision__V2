"use client";

import { Camera, CloudUpload, Mail, Phone, User } from "lucide-react";
import { useRouter } from "next/navigation";
import { type ChangeEvent, type DragEvent, type FormEvent, type ReactNode, useRef, useState } from "react";
import { ApiError, createAnalysis, newPhotoId, startAnalysis, uploadPhoto } from "@/lib/api";
import { CROP_LIST } from "@/lib/crops";
import PhotoList, { type Item } from "./PhotoList";

const MAX_PHOTOS = 100;
const MAX_BYTES = 10 * 1024 * 1024;
const ACCEPT = "image/jpeg,image/png,image/webp";
const PARALLEL = 4;

const plural = (count: number) => `${count} photo${count === 1 ? "" : "s"}`;

/** Refusals that need no upload. The backend checks everything again, on the content. */
function refusal(file: File): string | undefined {
  if (/\.hei[cf]$/i.test(file.name)) return "HEIC photos are not supported. Use JPEG, PNG or WebP.";
  if (!/\.(jpe?g|png|webp)$/i.test(file.name)) return "Not supported. Use JPEG, PNG or WebP.";
  if (file.size > MAX_BYTES) return "Over 10 MB.";
}

export default function UploadPanel() {
  const router = useRouter();
  const token = useRef<string | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [locked, setLocked] = useState(false); // the analysis exists: its contact details are saved
  const [dragging, setDragging] = useState(false);

  const usable = items.filter((item) => item.state !== "refused");
  const sent = items.filter((item) => item.state === "added").length;
  const failed = items.some((item) => item.state === "failed");

  function add(files: File[]) {
    if (busy || !files.length) return;
    let room = MAX_PHOTOS - usable.length;
    let left = 0;
    const added: Item[] = [];
    for (const file of files) {
      const reason = refusal(file);
      if (!reason && room === 0) {
        left += 1;
        continue;
      }
      if (!reason) room -= 1;
      added.push({ id: newPhotoId(), file, state: reason ? "refused" : "ready", reason });
    }
    setItems([...items, ...added]);
    setMessage(left ? `Only ${MAX_PHOTOS} photos fit in one analysis. ${left} ${left === 1 ? "was" : "were"} not added.` : null);
  }

  function choose(event: ChangeEvent<HTMLInputElement>) {
    add(Array.from(event.target.files ?? []));
    event.target.value = ""; // the same file can be chosen again
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    add(Array.from(event.dataTransfer.files));
  }

  const update = (id: string, change: Partial<Item>) =>
    setItems((current) => current.map((item) => (item.id === id ? { ...item, ...change } : item)));

  /** Sends what is not sent yet, 4 photos at a time. */
  async function sendAll(analysis: string) {
    const queue = items.filter((item) => item.state === "ready" || item.state === "failed");
    const result = { added: sent, failed: 0 };
    async function next(): Promise<void> {
      const item = queue.shift();
      if (!item) return;
      update(item.id, { state: "sending" });
      try {
        const { refused_reason } = await uploadPhoto(analysis, item.id, item.file);
        if (!refused_reason) result.added += 1;
        update(item.id, refused_reason ? { state: "refused", reason: refused_reason } : { state: "added" });
      } catch (error) {
        if (error instanceof ApiError && error.status < 500) {
          update(item.id, { state: "refused", reason: error.message });
        } else {
          result.failed += 1;
          update(item.id, { state: "failed" });
        }
      }
      return next();
    }
    await Promise.all(Array.from({ length: PARALLEL }, next));
    return result;
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    if (!usable.length) return setMessage("Add at least one photo first.");
    const form = new FormData(event.currentTarget);
    const text = (field: string) => String(form.get(field) ?? "").trim() || undefined;
    setBusy(true);
    setMessage(null);
    try {
      if (!token.current) {
        const contact = { email: text("email") ?? "", name: text("name"), phone: text("phone") };
        token.current = (await createAnalysis(contact)).token;
        setLocked(true);
      }
      const result = await sendAll(token.current);
      if (result.failed) {
        setMessage(`${plural(result.failed)} could not be sent. Check your connection.`);
      } else if (!result.added) {
        setMessage("None of these photos can be used. Add others and try again.");
      } else {
        await startAnalysis(token.current);
        router.push(`/analysis/${token.current}`);
        return; // stay busy until the next page is shown
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 422) setMessage("Please check your email address.");
      else setMessage(error instanceof ApiError ? error.message : "The server cannot be reached. Please try again.");
    }
    setBusy(false);
  }

  return (
    <form onSubmit={submit} className="mt-8 grid gap-6 rounded-2xl border border-gray-500/30 p-4 md:grid-cols-2">
      <div className="flex min-w-0 flex-col gap-3">
        <div data-testid="drop-zone" onDrop={drop} onDragLeave={() => setDragging(false)}
          onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
          className={`flex min-h-56 flex-1 flex-col items-center justify-center gap-2 rounded-2xl border p-4 text-center ${
            dragging ? "border-dashed border-black bg-black/5" : "border-gray-500/30"}`}>
          <CloudUpload size={30} strokeWidth={1.5} aria-hidden />
          <p className="text-[13px]">
            <FileButton label="Choose photos" onChange={choose} disabled={busy} multiple
              className="font-semibold underline underline-offset-2">Choose photos</FileButton>
            <span className="font-light"> or drag &amp; drop</span>
          </p>
          <p className="text-sm text-gray-600">JPEG, PNG or WebP, up to 10 MB each, 100 photos at most</p>
          <p className="text-sm">Works only for {CROP_LIST} leaves.</p>
          <FileButton label="Take a photo" onChange={choose} disabled={busy} capture="environment"
            className="mt-2 flex items-center gap-2 rounded-xl border border-gray-500/50 px-4 py-2 text-sm md:hidden">
            <Camera size={16} aria-hidden /> Take a photo
          </FileButton>
        </div>
        {items.length > 0 && (
          <>
            <p className="text-sm font-medium" aria-live="polite">
              {busy ? `Sending ${sent} of ${plural(usable.length)}` : `${plural(usable.length)} ready`}
            </p>
            <PhotoList items={items} busy={busy} onRemove={(id) => setItems(items.filter((item) => item.id !== id))} />
          </>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        <h3 className="text-[16px] font-medium">Where should we send an alert?</h3>
        <p className="text-sm text-gray-600">
          We email you only if the risk is high. Photos are deleted after the analysis; high-risk ones are kept for 30 days.
        </p>
        <Field label="Email" name="email" type="email" required autoComplete="email" disabled={locked}
          placeholder="you@example.com" icon={<Mail size={20} strokeWidth={1.5} aria-hidden />} />
        <Field label="Name (optional)" name="name" autoComplete="name" disabled={locked} maxLength={200}
          placeholder="First and last name" icon={<User size={20} strokeWidth={1.5} aria-hidden />} />
        <Field label="Phone (optional)" name="phone" type="tel" autoComplete="tel" disabled={locked} maxLength={200}
          placeholder="+212" icon={<Phone size={20} strokeWidth={1.5} aria-hidden />} />
        <button disabled={busy} className="mt-2 self-start rounded-xl bg-black px-10 py-3 text-sm font-medium text-white disabled:opacity-60">
          {busy ? "Sending…" : failed ? "Retry" : "Analyse my photos"}
        </button>
        <p role="status" className="min-h-5 text-sm text-red-700">{message}</p>
      </div>
    </form>
  );
}

function FileButton({ label, className, children, ...input }: {
  label: string;
  className: string;
  children: ReactNode;
  onChange: (event: ChangeEvent<HTMLInputElement>) => void;
  disabled: boolean;
  multiple?: boolean;
  capture?: "environment";
}) {
  return (
    <label className={`cursor-pointer focus-within:outline-2 focus-within:outline-offset-2 ${className}`}>
      {children}
      <input type="file" aria-label={label} accept={ACCEPT} className="sr-only" {...input} />
    </label>
  );
}

function Field({ label, icon, ...input }: { label: string; icon: ReactNode } & React.ComponentProps<"input">) {
  return (
    <label className="block text-[13px] text-gray-600">
      {label}
      <span className="mt-1 flex h-11 items-center rounded-xl border border-gray-500/40 px-2 text-black focus-within:outline-2">
        {icon}
        <input className="h-full w-full min-w-0 px-2 text-base outline-none disabled:text-gray-500 md:text-sm" {...input} />
      </span>
    </label>
  );
}
