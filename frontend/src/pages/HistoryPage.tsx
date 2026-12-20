import React, { useCallback, useEffect, useState } from "react";
import { Download, Eye, History as HistoryIcon, Search, Trash2, X } from "lucide-react";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { apiRequest, resolveMediaUrl } from "../lib/api";

interface HistoryItem {
  job_id: string;
  image_id: string;
  original_filename: string;
  original_image_url: string;
  annotated_image_url: string | null;
  model_key: string;
  model_display_name: string;
  status: string;
  shrimp_count: number | null;
  mean_confidence: number | null;
  confidence_threshold: number;
  inference_time_ms: number | null;
  created_at: string;
}

interface DetailRecord {
  job_id: string;
  model_display_name: string;
  status: string;
  original_filename: string;
  original_image_url: string;
  annotated_image_url: string | null;
  shrimp_count: number;
  mean_confidence: number | null;
  confidence_threshold: number;
  inference_time_ms: number;
  preprocessing_time_ms: number;
  error_message: string | null;
  created_at: string;
}

export const HistoryPage: React.FC = () => {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [search, setSearch] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [selectedDetail, setSelectedDetail] = useState<DetailRecord | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (search.trim()) params.set("search", search.trim());
      if (modelFilter) params.set("model_key", modelFilter);
      const data = await apiRequest<HistoryItem[]>(`/api/detection/history?${params.toString()}`);
      setItems(data);
    } catch (err: any) {
      setError(err?.message || "Failed to fetch detection history.");
    } finally {
      setLoading(false);
    }
  }, [search, modelFilter]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const openDetails = async (jobId: string) => {
    try {
      const detail = await apiRequest<DetailRecord>(`/api/detection/${jobId}`);
      setSelectedDetail(detail);
    } catch (err: any) {
      setError(err?.message || "Failed to load detection details.");
    }
  };

  const handleDelete = async (jobId: string) => {
    try {
      await apiRequest(`/api/detection/${jobId}`, { method: "DELETE" });
      setItems((prev) => prev.filter((item) => item.job_id !== jobId));
      setConfirmDeleteId(null);
      if (selectedDetail?.job_id === jobId) {
        setSelectedDetail(null);
      }
    } catch (err: any) {
      setError(err?.message || "Failed to delete detection record.");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white flex items-center gap-2">
            <HistoryIcon className="w-6 h-6 text-aqua-500" />
            Detection History
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Search, inspect, download, and manage stored post-larval shrimp detection records.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search filename..."
              className="rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-900 pl-9 pr-3 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-aqua-500/40"
            />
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

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          {error}
        </div>
      )}

      {loading ? (
        <div className="min-h-[45vh] flex items-center justify-center">
          <ShrimpLoader mode="inline" size="md" message="Retrieving detection history..." />
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 dark:border-navy-700 bg-white dark:bg-navy-900 p-12 text-center text-xs text-slate-500">
          No detection records match your current search or filter criteria.
        </div>
      ) : (
        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 shadow-sm overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 dark:border-navy-800 text-[11px] uppercase text-slate-500 bg-slate-50/70 dark:bg-navy-950/50">
              <tr>
                <th className="py-3 px-4">Image</th>
                <th className="py-3 px-4">Model</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Count</th>
                <th className="py-3 px-4">Threshold</th>
                <th className="py-3 px-4">Duration</th>
                <th className="py-3 px-4">Date</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-navy-800">
              {items.map((item) => (
                <tr key={item.job_id} className="hover:bg-slate-50/70 dark:hover:bg-navy-800/40">
                  <td className="py-3 px-4">
                    <div className="flex items-center gap-3">
                      <img
                        src={resolveMediaUrl(item.annotated_image_url || item.original_image_url)}
                        alt={item.original_filename}
                        className="w-11 h-11 rounded-lg object-cover border border-slate-200 dark:border-navy-700 shrink-0"
                      />
                      <span className="font-medium text-navy-900 dark:text-white truncate max-w-[180px]">
                        {item.original_filename}
                      </span>
                    </div>
                  </td>
                  <td className="py-3 px-4 font-medium">{item.model_display_name}</td>
                  <td className="py-3 px-4">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        item.status === "completed"
                          ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                          : "bg-amber-500/10 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {item.status}
                    </span>
                  </td>
                  <td className="py-3 px-4 font-mono font-semibold">
                    {item.shrimp_count !== null ? item.shrimp_count : "—"}
                  </td>
                  <td className="py-3 px-4 font-mono">{item.confidence_threshold.toFixed(2)}</td>
                  <td className="py-3 px-4 font-mono">
                    {item.inference_time_ms !== null ? `${item.inference_time_ms.toFixed(1)} ms` : "—"}
                  </td>
                  <td className="py-3 px-4 text-slate-500">
                    {new Date(item.created_at).toLocaleDateString()}
                  </td>
                  <td className="py-3 px-4">
                    <div className="flex items-center justify-end gap-1.5">
                      <button
                        type="button"
                        onClick={() => openDetails(item.job_id)}
                        title="View details"
                        className="p-1.5 rounded-lg border border-slate-200 dark:border-navy-700 hover:bg-slate-100 dark:hover:bg-navy-800"
                      >
                        <Eye className="w-3.5 h-3.5" />
                      </button>
                      {item.annotated_image_url && (
                        <a
                          href={resolveMediaUrl(item.annotated_image_url)}
                          download={`jananetra_${item.job_id}.jpg`}
                          title="Download annotated image"
                          className="p-1.5 rounded-lg border border-slate-200 dark:border-navy-700 hover:bg-slate-100 dark:hover:bg-navy-800"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </a>
                      )}
                      {confirmDeleteId === item.job_id ? (
                        <button
                          type="button"
                          onClick={() => handleDelete(item.job_id)}
                          className="px-2 py-1 rounded-lg bg-rose-600 text-white text-[11px] font-semibold"
                        >
                          Confirm
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(item.job_id)}
                          title="Delete record"
                          className="p-1.5 rounded-lg border border-slate-200 dark:border-navy-700 text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/30"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Details Modal */}
      {selectedDetail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-navy-950/75 p-4 backdrop-blur-xs">
          <div className="w-full max-w-3xl rounded-2xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-900 p-6 shadow-elevated space-y-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="font-display font-bold text-lg text-navy-900 dark:text-white">
                  {selectedDetail.original_filename}
                </h2>
                <p className="text-xs text-slate-500">
                  {selectedDetail.model_display_name} • {new Date(selectedDetail.created_at).toLocaleString()}
                </p>
              </div>
              <button
                type="button"
                aria-label="Close modal"
                onClick={() => setSelectedDetail(null)}
                className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-navy-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="grid sm:grid-cols-2 gap-4">
              <div>
                <div className="text-xs font-semibold text-slate-500 mb-1">Original Image</div>
                <img
                  src={resolveMediaUrl(selectedDetail.original_image_url)}
                  alt="Original"
                  className="w-full h-60 object-contain rounded-xl border border-slate-200 dark:border-navy-700"
                />
              </div>
              <div>
                <div className="text-xs font-semibold text-aqua-600 dark:text-aqua-300 mb-1">
                  Annotated Output ({selectedDetail.shrimp_count} shrimp)
                </div>
                {selectedDetail.annotated_image_url ? (
                  <img
                    src={resolveMediaUrl(selectedDetail.annotated_image_url)}
                    alt="Annotated"
                    className="w-full h-60 object-contain rounded-xl border border-aqua-400/40"
                  />
                ) : (
                  <div className="h-60 rounded-xl border border-dashed border-slate-300 dark:border-navy-700 flex items-center justify-center p-4 text-center text-xs text-slate-500">
                    {selectedDetail.error_message || "No annotated image generated for this job status."}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
