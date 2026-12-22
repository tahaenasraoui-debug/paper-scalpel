import React, { useRef, useState } from "react";
import { Loader2 } from "lucide-react";

export interface AddPaperHandlers {
  onUploadPdf: (file: File, stripReferences: boolean) => Promise<void>;
  onIngestArxiv: (arxivIdOrUrl: string, stripReferences: boolean) => Promise<void>;
}

interface AddPaperProps extends AddPaperHandlers {
  onAdded?: () => void;
}

const EXAMPLES = [
  { id: "1706.03762", label: "Attention Is All You Need" },
  { id: "2305.14314", label: "QLoRA" },
  { id: "2205.14135", label: "FlashAttention" },
];

/** The one way to add a paper, used on the home screen and in the dialog. */
export const AddPaper: React.FC<AddPaperProps> = ({ onUploadPdf, onIngestArxiv, onAdded }) => {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const run = async (task: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await task();
      setQuery("");
      onAdded?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const addFile = (file?: File) => file && run(() => onUploadPdf(file, true));
  const addArxiv = (id: string) => id.trim() && run(() => onIngestArxiv(id.trim(), true));

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        addFile(e.dataTransfer.files?.[0]);
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault();
          addArxiv(query);
        }}
      >
        <label htmlFor="arxiv-id" className="block font-medium mb-2">
          arXiv link or ID
        </label>
        <div className="flex gap-2">
          <input
            id="arxiv-id"
            type="text"
            value={query}
            disabled={busy}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="2312.00752"
            className={`min-w-0 flex-1 h-12 px-4 rounded bg-surface border text-lg placeholder:text-muted/70 ${
              dragging ? "border-primary" : "border-muted/60"
            }`}
          />
          <button
            type="submit"
            disabled={busy || !query.trim()}
            className="h-12 px-4 sm:px-5 shrink-0 rounded bg-primary text-on-primary font-semibold disabled:opacity-50 inline-flex items-center gap-2"
          >
            {busy && <Loader2 className="w-4 h-4 animate-spin" />}
            {busy ? "Reading" : "Open paper"}
          </button>
        </div>
      </form>

      <p className="mt-3 text-muted">
        or{" "}
        <button
          type="button"
          disabled={busy}
          onClick={() => fileRef.current?.click()}
          className="text-primary underline underline-offset-4 hover:decoration-2"
        >
          choose a PDF
        </button>{" "}
        from your computer, or drop one here.
      </p>
      <input
        ref={fileRef}
        type="file"
        accept="application/pdf,.pdf"
        className="hidden"
        onChange={(e) => addFile(e.target.files?.[0])}
      />

      {busy && (
        <p role="status" className="mt-3 text-muted">
          Reading the pages, tables and equations. A long paper can take a minute.
        </p>
      )}
      {error && (
        <p role="alert" className="mt-3 text-danger">
          {error}
        </p>
      )}

      <p className="mt-6 text-muted">
        To try it out:{" "}
        {EXAMPLES.map((ex, i) => (
          <React.Fragment key={ex.id}>
            {i > 0 && ", "}
            <button
              type="button"
              disabled={busy}
              onClick={() => addArxiv(ex.id)}
              className="text-primary hover:underline underline-offset-4"
            >
              {ex.label}
            </button>
          </React.Fragment>
        ))}
      </p>
    </div>
  );
};
