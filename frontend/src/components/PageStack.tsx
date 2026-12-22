import React, { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { HighlightTarget } from "../types";

const KIND_LABEL: Record<HighlightTarget["kind"], string> = {
  pdf: "Page",
  section: "Section",
  equation: "Equation",
  table: "Table",
  figure: "Figure",
};

interface PageStackProps {
  paperId: string;
  target: HighlightTarget | null;
}

/** The paper's real pages. A cited source is scrolled to and marked in place. */
export const PageStack: React.FC<PageStackProps> = ({ paperId, target }) => {
  const [sizes, setSizes] = useState<Array<{ width: number; height: number }>>([]);
  const [spot, setSpot] = useState<{ page: number; box?: number[] } | null>(null);
  const [notice, setNotice] = useState("");
  const scroller = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let live = true;
    setSizes([]);
    setSpot(null);
    setNotice("");
    api
      .getPageSizes(paperId)
      .then((s) => live && setSizes(s))
      .catch((err) => live && setNotice(err instanceof Error ? err.message : String(err)));
    return () => {
      live = false;
    };
  }, [paperId]);

  useEffect(() => {
    if (!target) return;
    let live = true;
    setNotice("");
    if (target.kind === "pdf") {
      setSpot(target.page ? { page: target.page } : null);
      return;
    }
    const name = /^\d|^[A-Z](\.\d|$)/.test(target.ref) ? `${KIND_LABEL[target.kind]} ${target.ref}` : target.ref;
    api
      .locate(paperId, target.kind, target.ref)
      .then((found) => {
        if (!live) return;
        if (found.page) setSpot({ page: found.page, box: found.box });
        else {
          setSpot(null);
          setNotice(`Couldn’t find ${name} on the pages of this paper.`);
        }
      })
      .catch(() => live && setNotice(`Couldn’t look up ${name}.`));
    return () => {
      live = false;
    };
  }, [paperId, target]);

  useEffect(() => {
    if (!spot || sizes.length === 0 || !scroller.current) return;
    const page = scroller.current.querySelector<HTMLElement>(`[data-page="${spot.page}"]`);
    if (!page) return;
    const inPage = (spot.box?.[1] ?? 0) * page.offsetHeight;
    const lead = spot.box ? scroller.current.clientHeight * 0.3 : 12;
    scroller.current.scrollTo({ top: page.offsetTop + inPage - lead });
  }, [spot, sizes]);

  return (
    <div className="relative h-full">
      {notice && (
        <p role="status" className="absolute z-10 inset-x-4 top-3 px-4 py-3 rounded bg-surface text-ink shadow-md">
          {notice}
        </p>
      )}
      <div ref={scroller} className="relative h-full overflow-y-auto px-4 sm:px-6 py-5 space-y-5">
        {sizes.map((size, i) => (
          <div
            key={i}
            data-page={i + 1}
            className="relative max-w-[900px] mx-auto bg-white shadow-[0_1px_3px_rgb(0_0_0/.3)]"
            style={{ aspectRatio: `${size.width} / ${size.height}` }}
          >
            <img
              src={`/api/papers/${paperId}/pages/${i + 1}?width=1200`}
              alt={`Page ${i + 1} of ${sizes.length}`}
              loading={spot?.page === i + 1 ? "eager" : "lazy"}
              className="absolute inset-0 w-full h-full"
            />
            {spot?.page === i + 1 && spot.box && (
              <div
                aria-hidden="true"
                className="absolute rounded-sm bg-[#ffe27a] mix-blend-multiply outline outline-2 outline-[#1854b0]"
                style={{
                  left: `calc(${spot.box[0] * 100}% - 6px)`,
                  top: `calc(${spot.box[1] * 100}% - 4px)`,
                  width: `calc(${(spot.box[2] - spot.box[0]) * 100}% + 12px)`,
                  height: `calc(${(spot.box[3] - spot.box[1]) * 100}% + 8px)`,
                }}
              />
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
