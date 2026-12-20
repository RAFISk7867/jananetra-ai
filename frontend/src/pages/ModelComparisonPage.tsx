import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, GitCompare, AlertTriangle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { apiRequest } from "../lib/api";

interface ModelSpec {
  model_key: string;
  display_name: string;
  architecture_family: string;
  input_size: number;
  backbone_name: string;
  neck_name: string;
  head_name: string;
  eigencam_target_layer: string;
  eigencam_compatible: boolean;
  checkpoint_path: string;
  weights_loaded: boolean;
  status: string;
  device: string;
  parameter_count: number | null;
  missing_requirements: string[];
  description: string;
}

interface EvaluationRecord {
  id: string;
  model_key: string;
  dataset_name: string;
  dataset_split: string;
  num_images: number;
  num_ground_truth_boxes: number;
  precision_score: number | null;
  recall_score: number | null;
  f1_score: number | null;
  map_50: number | null;
  map_50_95: number | null;
  mean_inference_time_ms: number | null;
  confusion_matrix: {
    true_positives: number;
    false_positives: number;
    false_negatives: number;
  } | null;
  created_at: string;
}

export const ModelComparisonPage: React.FC = () => {
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [evaluations, setEvaluations] = useState<EvaluationRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      try {
        const [mList, evalList] = await Promise.all([
          apiRequest<ModelSpec[]>("/api/models"),
          apiRequest<EvaluationRecord[]>("/api/models/evaluations"),
        ]);
        setModels(mList);
        setEvaluations(evalList);
      } catch (err: any) {
        setError(err?.message || "Failed to load model comparison data.");
      } finally {
        setLoading(false);
      }
    };
    load();
  }, []);

  if (loading) {
    return (
      <div className="min-h-[60vh] flex items-center justify-center">
        <ShrimpLoader mode="inline" size="md" message="Comparing detection models..." />
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800">
        {error}
      </div>
    );
  }

  const latestByModel: Record<string, EvaluationRecord | undefined> = {};
  for (const ev of evaluations) {
    if (!latestByModel[ev.model_key]) {
      latestByModel[ev.model_key] = ev;
    }
  }

  const yoloEval = latestByModel["yolov12_dualattn"];
  const rtdetrEval = latestByModel["rtdetr_swindconv"];
  const hasAnyEvaluation = Boolean(yoloEval || rtdetrEval);

  const chartData = hasAnyEvaluation
    ? [
        {
          metric: "Precision",
          "YOLOv12-DualAttn": yoloEval?.precision_score ?? 0,
          "RT-DETR-SwinDConv": rtdetrEval?.precision_score ?? 0,
        },
        {
          metric: "Recall",
          "YOLOv12-DualAttn": yoloEval?.recall_score ?? 0,
          "RT-DETR-SwinDConv": rtdetrEval?.recall_score ?? 0,
        },
        {
          metric: "F1-Score",
          "YOLOv12-DualAttn": yoloEval?.f1_score ?? 0,
          "RT-DETR-SwinDConv": rtdetrEval?.f1_score ?? 0,
        },
        {
          metric: "mAP@0.50",
          "YOLOv12-DualAttn": yoloEval?.map_50 ?? 0,
          "RT-DETR-SwinDConv": rtdetrEval?.map_50 ?? 0,
        },
      ]
    : [];

  const formatMetric = (val: number | null | undefined) =>
    typeof val === "number" ? `${(val * 100).toFixed(2)}%` : "Not evaluated";

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white flex items-center gap-2">
          <GitCompare className="w-6 h-6 text-aqua-500" />
          Model Comparison & Evaluation
        </h1>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
          Side-by-side comparison of YOLOv12-DualAttn and RT-DETR-SwinDConv architectures and
          measured validation benchmarks.
        </p>
      </div>

      {/* Measured Evaluation Metrics */}
      <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display font-bold text-lg text-navy-900 dark:text-white">
              Quantitative Validation Metrics
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Calculated strictly from real predictions vs. ground-truth annotations. Unmeasured
              metrics remain marked &ldquo;Not evaluated&rdquo;.
            </p>
          </div>
          {!hasAnyEvaluation && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 dark:bg-navy-800 px-3 py-1 text-xs font-semibold text-slate-600 dark:text-slate-300">
              <AlertCircle className="w-3.5 h-3.5" />
              No ground-truth evaluation runs recorded yet
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-navy-800">
              <tr>
                <th className="py-3 pr-4">Metric</th>
                <th className="py-3 px-4">YOLOv12-DualAttn</th>
                <th className="py-3 px-4">RT-DETR-SwinDConv</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-navy-800 text-xs sm:text-sm">
              <tr>
                <td className="py-3 pr-4 font-medium">Dataset &amp; Split</td>
                <td className="py-3 px-4 font-mono">
                  {yoloEval ? `${yoloEval.dataset_name} (${yoloEval.dataset_split})` : "Not evaluated"}
                </td>
                <td className="py-3 px-4 font-mono">
                  {rtdetrEval ? `${rtdetrEval.dataset_name} (${rtdetrEval.dataset_split})` : "Not evaluated"}
                </td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">Precision (IoU=0.50)</td>
                <td className="py-3 px-4 font-mono">{formatMetric(yoloEval?.precision_score)}</td>
                <td className="py-3 px-4 font-mono">{formatMetric(rtdetrEval?.precision_score)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">Recall (IoU=0.50)</td>
                <td className="py-3 px-4 font-mono">{formatMetric(yoloEval?.recall_score)}</td>
                <td className="py-3 px-4 font-mono">{formatMetric(rtdetrEval?.recall_score)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">F1-Score</td>
                <td className="py-3 px-4 font-mono">{formatMetric(yoloEval?.f1_score)}</td>
                <td className="py-3 px-4 font-mono">{formatMetric(rtdetrEval?.f1_score)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">mAP@0.50</td>
                <td className="py-3 px-4 font-mono">{formatMetric(yoloEval?.map_50)}</td>
                <td className="py-3 px-4 font-mono">{formatMetric(rtdetrEval?.map_50)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">mAP@0.50:0.95</td>
                <td className="py-3 px-4 font-mono">{formatMetric(yoloEval?.map_50_95)}</td>
                <td className="py-3 px-4 font-mono">{formatMetric(rtdetrEval?.map_50_95)}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium">Mean Inference Time</td>
                <td className="py-3 px-4 font-mono">
                  {yoloEval?.mean_inference_time_ms != null ? `${yoloEval.mean_inference_time_ms} ms` : "Not evaluated"}
                </td>
                <td className="py-3 px-4 font-mono">
                  {rtdetrEval?.mean_inference_time_ms != null ? `${rtdetrEval.mean_inference_time_ms} ms` : "Not evaluated"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {hasAnyEvaluation ? (
          <div className="h-64 pt-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="metric" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Legend />
                <Bar dataKey="YOLOv12-DualAttn" fill="#0D9488" radius={[6, 6, 0, 0]} />
                <Bar dataKey="RT-DETR-SwinDConv" fill="#0F4C81" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-200 dark:border-navy-700 bg-slate-50/70 dark:bg-navy-950/60 p-5 text-xs space-y-2">
            <div className="font-semibold text-navy-900 dark:text-white">
              How to run a genuine dataset evaluation:
            </div>
            <p className="text-slate-600 dark:text-slate-400">
              Place your labeled YOLO validation dataset and trained checkpoints, then execute:
            </p>
            <pre className="font-mono text-[11px] bg-white dark:bg-navy-900 border border-slate-200 dark:border-navy-800 rounded-lg p-3 overflow-x-auto">
              python -m computer_vision.evaluate --model yolov12_dualattn --dataset ./datasets/shrimp_pl --name shrimp_val
            </pre>
          </div>
        )}
      </div>

      {/* Measured Architectural Specification Comparison */}
      <div className="grid lg:grid-cols-2 gap-6">
        {models.map((m) => (
          <div
            key={m.model_key}
            className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 space-y-4 shadow-sm"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <Cpu className="w-5 h-5 text-aqua-500" />
                  <h3 className="font-display text-lg font-bold text-navy-900 dark:text-white">
                    {m.display_name}
                  </h3>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  {m.architecture_family}
                </p>
              </div>
              {m.weights_loaded ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                  <CheckCircle2 className="w-3.5 h-3.5" /> Weights Ready
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-0.5 text-[11px] font-semibold text-amber-700 dark:text-amber-300">
                  <AlertTriangle className="w-3.5 h-3.5" /> Awaiting Weights
                </span>
              )}
            </div>

            <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
              {m.description}
            </p>

            <dl className="grid grid-cols-2 gap-3 text-xs pt-2 border-t border-slate-100 dark:border-navy-800">
              <div>
                <dt className="text-slate-400">Backbone</dt>
                <dd className="font-medium text-navy-900 dark:text-slate-100 mt-0.5">{m.backbone_name}</dd>
              </div>
              <div>
                <dt className="text-slate-400">Neck / Encoder</dt>
                <dd className="font-medium text-navy-900 dark:text-slate-100 mt-0.5">{m.neck_name}</dd>
              </div>
              <div>
                <dt className="text-slate-400">Detection Head</dt>
                <dd className="font-medium text-navy-900 dark:text-slate-100 mt-0.5">{m.head_name}</dd>
              </div>
              <div>
                <dt className="text-slate-400">PyTorch Parameters (Measured)</dt>
                <dd className="font-mono font-semibold text-aqua-600 dark:text-aqua-300 mt-0.5">
                  {m.parameter_count ? m.parameter_count.toLocaleString() : "—"}
                </dd>
              </div>
              <div>
                <dt className="text-slate-400">EigenCAM Target Layer</dt>
                <dd className="font-mono text-navy-900 dark:text-slate-100 mt-0.5">{m.eigencam_target_layer}</dd>
              </div>
              <div>
                <dt className="text-slate-400">Execution Device</dt>
                <dd className="font-mono text-navy-900 dark:text-slate-100 mt-0.5">{m.device}</dd>
              </div>
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
};
