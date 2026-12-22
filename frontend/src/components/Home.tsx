import React from "react";
import type { PaperSummary } from "../types";
import { AddPaper, type AddPaperHandlers } from "./AddPaper";

interface HomeProps extends AddPaperHandlers {
  papers: PaperSummary[];
  onSelectPaper: (paperId: string) => void;
}

const MARKS = [
  { cls: "mark", text: "Section 3.2", meaning: "It’s in the paper. Click to see the page." },
  { cls: "mark mark-missing", text: "Section 9.4", meaning: "The paper has no such section." },
  { cls: "mark mark-check", text: "Table 2", meaning: "The number in this sentence isn’t there. Check it yourself." },
  { cls: "mark-unsourced", text: "91.3", meaning: "The number has no citation, so nothing was checked." },
];

export const Home: React.FC<HomeProps> = ({ papers, onSelectPaper, ...handlers }) => (
  <main className="flex-1 overflow-y-auto">
    <div className="max-w-6xl mx-auto px-5 sm:px-8 pt-12 sm:pt-20 pb-16">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-[1.15fr_1fr] lg:gap-20 items-start">
        <div>
          <h1 className="text-4xl sm:text-5xl font-bold leading-[1.08] tracking-tight text-balance">
            Read a paper with AI, and see where it’s wrong
          </h1>
          <p className="mt-5 mb-9 text-lg text-muted max-w-[52ch]">
            A language model explains the paper. Every section, table and number it cites is then
            looked up in the PDF.
          </p>
          <AddPaper {...handlers} />
        </div>

        <figure className="bg-surface p-7 sm:p-9 shadow-[0_1px_2px_rgb(0_0_0/.18)]">
          <figcaption className="font-semibold mb-5">How citations are marked</figcaption>
          <dl className="space-y-5">
            {MARKS.map((m) => (
              <div key={m.text}>
                <dt className="font-serif text-xl">
                  <span className={`${m.cls} !cursor-default`}>{m.text}</span>
                </dt>
                <dd className="mt-1 text-muted">{m.meaning}</dd>
              </div>
            ))}
          </dl>
        </figure>
      </div>

      {papers.length > 0 && (
        <section className="mt-20">
          <h2 className="text-xl font-semibold mb-5">Your papers</h2>
          <ul className="grid gap-x-7 gap-y-9 grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
            {papers.map((p) => (
              <li key={p.paper_id}>
                <button
                  type="button"
                  onClick={() => onSelectPaper(p.paper_id)}
                  className="group text-left w-full"
                >
                  <img
                    src={`/api/papers/${p.paper_id}/pages/1?width=420`}
                    alt=""
                    loading="lazy"
                    className="w-full aspect-[17/22] object-cover object-top bg-white shadow-[0_1px_3px_rgb(0_0_0/.3)] group-hover:shadow-[0_6px_16px_rgb(0_0_0/.28)] transition-shadow"
                  />
                  <span className="mt-3 block font-medium leading-snug group-hover:text-primary">
                    {p.title}
                  </span>
                  <span className="block mt-1 text-sm text-muted">{p.page_count} pages</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  </main>
);
