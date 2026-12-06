import React, { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import type { BenchmarkChart } from "../types";

interface BenchmarkChartsProps {
  charts: BenchmarkChart[];
}

const CHART_PALETTE = ["#ef4444", "#e5e7eb", "#f59e0b", "#71717a", "#b31b1b"];

export const BenchmarkCharts: React.FC<BenchmarkChartsProps> = ({ charts }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (!charts.length) {
    return (
      <div className="p-6 text-center text-xs text-muted border border-border rounded-md bg-canvas/50">
        No numeric benchmark tables could be plotted automatically for this paper.
      </div>
    );
  }

  const chart = charts[Math.min(selectedIdx, charts.length - 1)];

  return (
    <div className="space-y-3 p-4 rounded-lg border border-border bg-canvas/60">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-ink">{chart.caption}</h3>
          <p className="font-mono text-[10px] text-muted">
            {chart.table_id} · Page {chart.page_number || "N/A"} · {chart.metric_columns.length} numeric metrics
          </p>
        </div>
        {charts.length > 1 && (
          <select
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            className="px-2.5 py-1 rounded border border-border bg-surface text-xs text-ink"
          >
            {charts.map((c, idx) => (
              <option key={c.table_id} value={idx}>
                {c.table_id} (p.{c.page_number || "?"})
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chart.rows} margin={{ top: 10, right: 20, left: 4, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis
              dataKey="label"
              tick={{ fill: "var(--muted)", fontSize: 11 }}
              axisLine={{ stroke: "var(--border)" }}
            />
            <YAxis
              tick={{ fill: "var(--muted)", fontSize: 11 }}
              axisLine={{ stroke: "var(--border)" }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border)",
                color: "var(--text)",
                fontSize: "12px",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "11px" }} />
            {chart.metric_columns.slice(0, 4).map((col, idx) => (
              <Bar
                key={col}
                dataKey={col}
                fill={CHART_PALETTE[idx % CHART_PALETTE.length]}
                radius={[4, 4, 0, 0]}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
