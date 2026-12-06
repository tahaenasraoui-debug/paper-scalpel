import React, { useState } from "react";
import { FileUp, Globe, Loader2, X } from "lucide-react";

interface IngestModalProps {
  open: boolean;
  onClose: () => void;
  onUploadPdf: (file: File, stripReferences: boolean) => Promise<void>;
  onIngestArxiv: (arxivIdOrUrl: string, stripReferences: boolean) => Promise<void>;
}

const SAMPLE_ARXIV = [
  { id: "1706.03762", label: "Attention Is All You Need" },
  { id: "2305.14314", label: "QLoRA" },
  { id: "2205.14135", label: "FlashAttention" },
];

export const IngestModal: React.FC<IngestModalProps> = ({
  open,
  onClose,
  onUploadPdf,
  onIngestArxiv,
}) => {
  const [arxivInput, setArxivInput] = useState("");
  const [stripRefs, setStripRefs] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  if (!open) return null;

  const handleArxivSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!arxivInput.trim()) return;
    setLoading(true);
    setError("");
    try {
      await onIngestArxiv(arxivInput.trim(), stripRefs);
      setArxivInput("");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      await onUploadPdf(file, stripRefs);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Ingest research paper"
    >
      <div className="w-full max-w-lg rounded-lg border border-border bg-surface shadow-2xl overflow-hidden">
        <div className="px-5 py-3.5 border-b border-border flex items-center justify-between">
          <h2 className="text-sm font-semibold text-ink">Ingest Academic Paper</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="p-1 rounded text-muted hover:text-ink cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-5">
          {error && (
            <div className="p-3 rounded-md border border-danger/50 bg-danger/10 text-xs text-danger">
              {error}
            </div>
          )}

          {/* arXiv Fetch */}
          <form onSubmit={handleArxivSubmit} className="space-y-2.5">
            <label className="block text-xs font-medium text-ink">
              Fetch via arXiv ID or URL (auto-downloads lossless LaTeX source + PDF)
            </label>
            <div className="flex gap-2">
              <div className="relative flex-1">
                <Globe className="w-3.5 h-3.5 text-muted absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={arxivInput}
                  onChange={(e) => setArxivInput(e.target.value)}
                  placeholder="1706.03762 or https://arxiv.org/abs/..."
                  className="w-full pl-8 pr-3 py-2 rounded-md border border-border bg-canvas text-xs text-ink font-mono placeholder:text-muted/70"
                />
              </div>
              <button
                type="submit"
                disabled={loading || !arxivInput.trim()}
                className="px-4 py-2 rounded-md bg-primary hover:bg-primary/90 disabled:opacity-50 text-on-primary text-xs font-medium flex items-center gap-1.5 cursor-pointer"
              >
                {loading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Fetch
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5 pt-1">
              {SAMPLE_ARXIV.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => setArxivInput(sample.id)}
                  className="px-2 py-0.5 rounded border border-border bg-canvas hover:border-accent text-[11px] font-mono text-muted hover:text-accent cursor-pointer"
                >
                  {sample.id} · {sample.label}
                </button>
              ))}
            </div>
          </form>

          <div className="flex items-center gap-3 text-[11px] text-muted">
            <div className="h-px flex-1 bg-border" />
            <span>OR UPLOAD LOCAL PDF</span>
            <div className="h-px flex-1 bg-border" />
          </div>

          {/* Drag & Drop PDF */}
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
            className={`block border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${
              dragging
                ? "border-accent bg-primary/10"
                : "border-border bg-canvas hover:border-accent/60"
            }`}
          >
            <input
              type="file"
              accept="application/pdf,.pdf"
              className="hidden"
              disabled={loading}
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <FileUp className="w-6 h-6 text-accent mx-auto mb-2" />
            <p className="text-xs font-medium text-ink">
              {loading ? "Parsing multi-column layout, tables & equations..." : "Drop PDF here or click to browse"}
            </p>
            <p className="text-[11px] text-muted mt-1">
              Supports NeurIPS, ICML, ICLR, CVPR, ACL, IEEE & arXiv PDFs up to 50 MB
            </p>
          </label>

          <label className="flex items-center gap-2 text-xs text-muted cursor-pointer">
            <input
              type="checkbox"
              checked={stripRefs}
              onChange={(e) => setStripRefs(e.target.checked)}
              className="accent-primary"
            />
            <span>Strip References/Bibliography before LLM ingestion (saves 20-30% tokens)</span>
          </label>
        </div>
      </div>
    </div>
  );
};
