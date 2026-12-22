/** Calls to the backend. /api/* is rewritten to it by next.config.ts. */

export type Risk = "high" | "medium" | "uncertain" | "low";

export type Finding = { crop: string; disease: string; photos: number; share: number };

export type PhotoView = {
  id: string;
  filename: string;
  refused_reason: string | null;
  status: "healthy" | "diseased" | "uncertain" | null;
  confidence: number | null;
  crop: string | null;
  disease: string | null;
  check_again: boolean;
  image: "available" | "expired" | null;
};

export type AnalysisView = {
  state: "uploading" | "queued" | "processing" | "done" | "failed";
  done: number;
  total: number;
  risk: Risk | null;
  summary: {
    total: number;
    healthy: number;
    diseased: number;
    uncertain: number;
    refused: number;
    diseases: Finding[];
    alerts: Finding[];
    check_again: number;
  } | null;
  report: { explanation: string; next_steps: string[] } | null;
  model_version: number | null;
  error: string | null;
  email: "sent" | "pending" | "failed" | null;
  created_at: string;
  photos: PhotoView[];
};

export type Contact = { email: string; name?: string; phone?: string };

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api/analyses${path}`, { cache: "no-store", ...init });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : "Something went wrong. Please try again.";
    throw new ApiError(response.status, detail);
  }
  return response.json();
}

export function createAnalysis(contact: Contact): Promise<{ token: string }> {
  return call("", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(contact) });
}

/** crypto.randomUUID only exists on https and localhost. */
export function newPhotoId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("")
    .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");
}

/**
 * Tries 3 times when the connection or the server fails; a refusal by the server is final.
 * The same id on every try lets the server recognise a photo whose first answer was lost.
 */
export async function uploadPhoto(token: string, photoId: string, file: File): Promise<{ refused_reason: string | null }> {
  for (let attempt = 1; ; attempt += 1) {
    try {
      const body = new FormData();
      body.append("photo_id", photoId);
      body.append("image", file);
      return await call(`/${token}/images`, { method: "POST", body });
    } catch (error) {
      const final = error instanceof ApiError && error.status < 500;
      if (final || attempt === 3) throw error;
      await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
    }
  }
}

export const startAnalysis = (token: string) => call<{ state: string }>(`/${token}/start`, { method: "POST" });

export const getAnalysis = (token: string) => call<AnalysisView>(`/${encodeURIComponent(token)}`);

export const photoUrl = (token: string, id: string) => `/api/analyses/${encodeURIComponent(token)}/images/${id}`;
