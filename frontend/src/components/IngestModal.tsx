import React, { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { AddPaper, type AddPaperHandlers } from "./AddPaper";

interface IngestModalProps extends AddPaperHandlers {
  open: boolean;
  onClose: () => void;
}

export const IngestModal: React.FC<IngestModalProps> = ({ open, onClose, ...handlers }) => {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    if (open) ref.current?.showModal();
    else ref.current?.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      aria-labelledby="add-paper-title"
      className="w-[min(36rem,calc(100vw-2rem))] rounded-md bg-surface-2 text-ink p-7 shadow-2xl backdrop:bg-black/50"
    >
      <div className="flex items-center justify-between mb-6">
        <h2 id="add-paper-title" className="text-xl font-semibold">
          Add a paper
        </h2>
        <button type="button" onClick={onClose} aria-label="Close" className="p-2 -m-2 text-muted hover:text-ink">
          <X className="w-5 h-5" />
        </button>
      </div>
      {open && <AddPaper {...handlers} onAdded={onClose} />}
    </dialog>
  );
};
