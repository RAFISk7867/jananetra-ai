import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Clock,
  Image as ImageIcon,
  ScanSearch,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { AnimatedMetric } from "../components/cinematic/AnimatedMetric";
import { motion } from "framer-motion";
import { apiRequest, resolveMediaUrl } from "../lib/api";

interface OverviewData {
  total_images_uploaded: number;
  total_detection_jobs: number;
  completed_jobs: number;
  total_shrimp_detected: number;
  average_shrimp_per_image: number | null;
  average_inference_time_ms: number | null;
  models_ready_count: number;
  models_total_count: number;
  model_usage: { model_key: string; model_display_name: string; job_count: number }[];
  recent_jobs: {
    job_id: string;
    original_filename: string;
    original_image_url: string;
    model_display_name: string;
    status: string;
    shrimp_count: number | null;
    inference_time_ms: number | null;
    created_at: string;
  }[];
  recent_activity: { id: string; action_type: string; summary: string; created_at: string }[];
}

interface ModelStatusSummary {
  models_ready_count: number;
  models_total_count: number;
  models: {
    model_key: string;
    display_name: string;
    weights_loaded: boolean;
    status: string;
    checkpoint_path: string;
    parameter_count: number | null;
  }[];
}

export const OverviewPage: React.FC = () => {
  const [data, setData] = useState<OverviewData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const ov = await apiRequest<OverviewData>("/api/analytics/overview");
        if (active) {
          setData(ov);
        }
      } catch (err: any) {
        if (active) setError(err?.message || "Failed to load workspace overview.");
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="min-h-[60vh] flex items-center justify-center">
        <ShrimpLoader mode="inline" size="md" message="Preparing workspace overview..." />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        {error || "Unable to load overview metrics."}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white">
            Aquaculture Vision Overview
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Live database metrics and recent post-larval shrimp detection activity.
          </p>
        </div>
        <Link
          to="/app/detect"
          className="inline-flex items-center gap-2 rounded-xl bg-navy-900 dark:bg-aqua-500 px-4 py-2.5 text-sm font-semibold text-white dark:text-navy-950 hover:bg-navy-800 transition"
        >
          <ScanSearch className="w-4 h-4" />
          Open Shrimp Detection
        </Link>
      </div>

      {/* Database KPI Cards */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4, ease: "easeOut" }}
        className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4"
      >
        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm hover:-translate-y-0.5 hover:shadow-scientific transition">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Images Uploaded</span>
            <ImageIcon className="w-4 h-4 text-ocean-500" />
          </div>
          <div className="font-display text-3xl font-bold text-navy-900 dark:text-white mt-2">
            <AnimatedMetric value={data.total_images_uploaded} />
          </div>
          <div className="text-xs text-slate-400 mt-1">Persisted in local/PG storage</div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm hover:-translate-y-0.5 hover:shadow-scientific transition">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Completed Detections</span>
            <Activity className="w-4 h-4 text-aqua-500" />
          </div>
          <div className="font-display text-3xl font-bold text-navy-900 dark:text-white mt-2">
            <AnimatedMetric value={data.completed_jobs} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Out of {data.total_detection_jobs} total job(s)
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm hover:-translate-y-0.5 hover:shadow-scientific transition">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Total Shrimp Detected</span>
            <ScanSearch className="w-4 h-4 text-aqua-500" />
          </div>
          <div className="font-display text-3xl font-bold text-navy-900 dark:text-white mt-2">
            <AnimatedMetric value={data.total_shrimp_detected} />
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {data.average_shrimp_per_image !== null
              ? `Avg ${data.average_shrimp_per_image} per image`
              : "No completed counts yet"}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm hover:-translate-y-0.5 hover:shadow-scientific transition">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Mean Inference Time</span>
            <Clock className="w-4 h-4 text-ocean-500" />
          </div>
          <div className="font-display text-3xl font-bold text-navy-900 dark:text-white mt-2">
            {data.average_inference_time_ms !== null ? (
              <AnimatedMetric value={data.average_inference_time_ms} decimals={1} suffix=" ms" />
            ) : (
              "—"
            )}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {data.average_inference_time_ms !== null
              ? "Measured PyTorch runtime"
              : "Awaiting first inference"}
          </div>
        </div>
      </motion.div>

      {/* Model Usage & Recent Jobs */}
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
          <h3 className="font-display font-bold text-navy-900 dark:text-white mb-4">
            Model Usage Distribution
          </h3>
          {data.model_usage.length === 0 ? (
            <div className="h-56 flex flex-col items-center justify-center text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl p-6">
              <p className="font-medium text-slate-700 dark:text-slate-300">No detection jobs recorded yet</p>
              <p className="mt-1">Run shrimp detection to populate real model usage metrics.</p>
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.model_usage}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="model_display_name" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="job_count" name="Jobs" fill="#0D9488" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-display font-bold text-navy-900 dark:text-white">
              Recent Detection Jobs
            </h3>
            <Link
              to="/app/history"
              className="text-xs font-semibold text-ocean-600 dark:text-aqua-300 inline-flex items-center gap-1 hover:underline"
            >
              View All
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {data.recent_jobs.length === 0 ? (
            <div className="h-56 flex flex-col items-center justify-center text-center text-xs text-slate-500 border border-dashed border-slate-200 dark:border-navy-700 rounded-xl p-6">
              <p className="font-medium text-slate-700 dark:text-slate-300">Your detection workspace is ready</p>
              <p className="mt-1 max-w-sm">
                Upload an aquaculture tray image in Shrimp Detection to store real inference outputs.
              </p>
              <Link
                to="/app/detect"
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-navy-900 text-white px-3.5 py-2 text-xs font-semibold"
              >
                Upload Image
              </Link>
            </div>
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-navy-800">
              {data.recent_jobs.map((job) => (
                <div key={job.job_id} className="py-3 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <img
                      src={resolveMediaUrl(job.original_image_url)}
                      alt={job.original_filename}
                      className="w-11 h-11 rounded-lg object-cover border border-slate-200 dark:border-navy-700 shrink-0"
                    />
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-navy-900 dark:text-white truncate">
                        {job.original_filename}
                      </div>
                      <div className="text-xs text-slate-500 dark:text-slate-400">
                        {job.model_display_name} • {new Date(job.created_at).toLocaleString()}
                      </div>
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <span
                      className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        job.status === "completed"
                          ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/10 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {job.status === "completed" ? `${job.shrimp_count ?? 0} shrimp` : job.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Recent Activity */}
      <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
        <h3 className="font-display font-bold text-navy-900 dark:text-white mb-4">
          Recent Workspace Activity
        </h3>
        {data.recent_activity.length === 0 ? (
          <p className="text-xs text-slate-500">No workspace events logged yet.</p>
        ) : (
          <ul className="space-y-2.5">
            {data.recent_activity.map((act) => (
              <li
                key={act.id}
                className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 text-xs border-b border-slate-100 dark:border-navy-800 pb-2 last:border-0"
              >
                <span className="text-slate-700 dark:text-slate-200">{act.summary}</span>
                <span className="font-mono text-[11px] text-slate-400 shrink-0">
                  {new Date(act.created_at).toLocaleString()}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
};
