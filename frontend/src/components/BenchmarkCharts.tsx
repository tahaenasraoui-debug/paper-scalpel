import React, { useState } from "react";
import type { BenchmarkChart, HighlightTarget } from "../types";

interface BenchmarkChartsProps {
  charts: BenchmarkChart[];
  onOpen: (target: HighlightTarget) => void;
}

/** One column of one table at a time: columns often use different units, so they never share an axis. */
export const BenchmarkCharts: React.FC<BenchmarkChartsProps> = ({ charts, onOpen }) => {
  const [tableIdx, setTableIdx] = useState(0);
  const [metricName, setMetricName] = useState("");

  const chart = charts[Math.min(tableIdx, charts.length - 1)];
  const metric = chart.metric_columns.includes(metricName) ? metricName : chart.metric_columns[0];
  const rows = chart.rows.filter((r) => typeof r[metric] === "number") as Array<Record<string, number | string>>;
  const max = Math.max(...rows.map((r) => Math.abs(Number(r[metric])))) || 1;
  const field = "mt-1 block w-full h-10 px-2.5 rounded border border-muted/70 bg-surface text-ink";
  const tableName = (c: BenchmarkChart) => c.caption.match(/^\W*(Table\s+[A-Z]?\.?\d+)/i)?.[1] ?? `Page ${c.page_number}`;

  return (
    <section>
      <div className="grid sm:grid-cols-2 gap-4">
        <label className="text-muted">
          Table
          <select value={tableIdx} onChange={(e) => setTableIdx(Number(e.target.value))} className={field}>
            {charts.map((c, i) => (
              <option key={c.table_id} value={i}>
                {tableName(c)}
              </option>
            ))}
          </select>
        </label>
        <label className="text-muted">
          Column
          <select value={metric} onChange={(e) => setMetricName(e.target.value)} className={field}>
            {chart.metric_columns.map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
        </label>
      </div>

      <h2 className="mt-8 text-xl font-semibold">{metric}</h2>
      <p className="mt-1 text-muted">
        {chart.caption}{" "}
        <button
          type="button"
          onClick={() => onOpen({ kind: "pdf", ref: tableName(chart), page: chart.page_number })}
          className="mark"
        >
          Page {chart.page_number}
        </button>
      </p>

      <dl className="mt-6 grid gap-x-4 gap-y-2 items-center" style={{ gridTemplateColumns: "minmax(5rem, auto) 1fr" }}>
        {rows.map((row, i) => (
          <React.Fragment key={i}>
            <dt className="max-w-[14rem] truncate" title={String(row.label)}>
              {row.label}
            </dt>
            <dd className="flex items-center gap-2.5">
              <span
                className="h-5 bg-primary rounded-r"
                style={{ width: `${(Math.abs(Number(row[metric])) / max) * 82}%` }}
              />
              <span className="tabular-nums">{row[metric]}</span>
            </dd>
          </React.Fragment>
        ))}
      </dl>
      <p className="mt-6 text-muted">
        Values as printed in the paper. Whether higher or lower is better depends on the column.
      </p>
    </section>
  );
};
