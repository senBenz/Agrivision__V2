type Named = { crop: string | null; disease: string | null };

/** "Tomato late blight" */
export const diseaseName = ({ crop, disease }: Named) =>
  `${crop} ${(disease ?? "").charAt(0).toLowerCase()}${(disease ?? "").slice(1)}`;

/** "A, B and C" */
export function names(items: Named[]): string {
  const words = items.map(diseaseName);
  return words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
}

/** Rounded down: the page never sounds more certain than the model. */
export const percent = (confidence: number) => `${Math.floor(confidence * 100 + 1e-9)}%`;
