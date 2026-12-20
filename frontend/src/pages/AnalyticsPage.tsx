import React, { useEffect, useState } from "react";
import { BarChart3, Filter } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { apiRequest } from "../lib/api";

interface TrendsResponse {
  days: number;
  model_key: string | null;
  total_records: number;
  daily_series: {
    date: string;
    jobs: number;
    completed_jobs: number;
    shrimp_detected: number;
    avg_duration_ms: number | null;
  }[];
  count_distribution: { range: string; count: number }[];
}

interface ModelPerfResponse {
  runtime_stats: {
    model_key: string;
    model_display_name: string;
    completed_jobs: number;
    avg_inference_time_ms: number | null;
    avg_shrimp_count: number | null;
    avg_confidence: number | null;
  }[];
  evaluations: any[];
}

export const AnalyticsPage: React.FC = () => {
  const [days, setDays] = useState<number>(30);
  const [modelFilter, setModelFilter] = useState<string>("");
  const [trends, setTrends] = useState<TrendsResponse | null>(null);
  const [perf, setPerf] = useState<ModelPerfResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams({ days: String(days) });
        if (modelFilter) params.set("model_key", modelFilter);
        const [tr, pf] = await Promise.all([
          apiRequest<TrendsResponse>(`/api/analytics/trends?${params.toString()}`),
          apiRequest<ModelPerfResponse>("/api/analytics/model-performance"),
        ]);
        if (active) {
          setTrends(tr);
          setPerf(pf);
        }
      } catch (err: any) {
        if (active) setError(err?.message || "Failed to load analytics.");
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [days, modelFilter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white flex items-center gap-2">
            <BarChart3 className="w-6 h-6 text-aqua-500" />
            Aquaculture Detection Analytics
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Real database-backed trends, count distributions, and runtime durations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center gap-2 rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs">
            <Filter className="w-3.5 h-3.5 text-slate-400" />
            <select
              value={days}
              onChange={(e) => setDays(Number(e.target.value))}
              className="bg-transparent focus:outline-none"
            >
              <option value={7}>Last 7 days</option>
              <option value={30}>Last 30 days</option>
              <option value={90}>Last 90 days</option>
              <option value={365}>Last 365 days</option>
            </select>
          </div>

          <select
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
            className="rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-900 px-3 py-2 text-xs"
          >
            <option value="">All Models</option>
            <option value="yolov12_dualattn">YOLOv12-DualAttn</option>
            <option value="rtdetr_swindconv">RT-DETR-SwinDConv</option>
          </select>
        </div>
      </div>

      {loading ? (
        <div className="min-h-[50vh] flex items-center justify-center">
          <ShrimpLoader mode="inline" size="md" message="Preparing analytical results..." />
        </div>
      ) : error ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800">
          {error}
        </div>
      ) : (
        <div className="space-y-6">
          <div className="grid lg:grid-cols-2 gap-6">
            {/* Shrimp Detection Trends */}
            <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
              <h2 className="font-display font-bold text-base text-navy-900 dark:text-white mb-4">
                Daily Shrimp Detection Volume
              </h2>
              {!trends || trends.daily_series.length === 0 ? (
                <div className="h-64 flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl">
                  No detection jobs recorded in this date window.
                </div>
              ) : (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={trends.daily_series}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Area
                        type="monotone"
                        dataKey="shrimp_detected"
                        name="Shrimp Detected"
                        stroke="#0D9488"
                        fill="#14B8A6"
                        fillOpacity={0.22}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            {/* Count Distribution */}
            <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
              <h2 className="font-display font-bold text-base text-navy-900 dark:text-white mb-4">
                Detection Count Distribution
              </h2>
              {!trends || trends.total_records === 0 ? (
                <div className="h-64 flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl">
                  Run completed detections to populate count distribution buckets.
                </div>
              ) : (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={trends.count_distribution}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="range" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" name="Images" fill="#0F4C81" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Processing Duration & Model Runtime Summary */}
          <div className="grid lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
              <h2 className="font-display font-bold text-base text-navy-900 dark:text-white mb-4">
                Mean Inference Duration (ms)
              </h2>
              {!trends || trends.daily_series.every((d) => d.avg_duration_ms === null) ? (
                <div className="h-56 flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl">
                  No completed inference latency measurements yet.
                </div>
              ) : (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={trends.daily_series}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="avg_duration_ms"
                        name="Inference (ms)"
                        stroke="#0F4C81"
                        strokeWidth={2}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
              <h2 className="font-display font-bold text-base text-navy-900 dark:text-white mb-4">
                Observed Model Runtime Summary
              </h2>
              {!perf || perf.runtime_stats.length === 0 ? (
                <div className="h-56 flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl p-4 text-center">
                  No completed model runs recorded in the database yet.
                </div>
              ) : (
                <div className="space-y-3">
                  {perf.runtime_stats.map((st) => (
                    <div
                      key={st.model_key}
                      className="rounded-xl border border-slate-200 dark:border-navy-700 p-4 text-xs space-y-1.5"
                    >
                      <div className="font-bold text-sm text-navy-900 dark:text-white">
                        {st.model_display_name}
                      </div>
                      <div className="grid grid-cols-3 gap-2 pt-1 font-mono">
                        <div>
                          <span className="text-slate-400 block font-sans text-[10px]">Jobs</span>
                          {st.completed_jobs}
                        </div>
                        <div>
                          <span className="text-slate-400 block font-sans text-[10px]">Avg ms</span>
                          {st.avg_inference_time_ms ?? "—"}
                        </div>
                        <div>
                          <span className="text-slate-400 block font-sans text-[10px]">Avg Conf</span>
                          {st.avg_confidence !== null ? `${(st.avg_confidence * 100).toFixed(1)}%` : "—"}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
