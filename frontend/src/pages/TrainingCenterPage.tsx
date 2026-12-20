import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Activity, Cpu, Database, Play, RefreshCw, Square, Terminal } from "lucide-react";
import { ShrimpLoader } from "../components/ShrimpLoader";

const NODE_API_BASE = (import.meta.env.VITE_NODE_API_URL || "http://localhost:5000").replace(/\/$/, "");
const TOKEN_KEY = "jananetra_access_token";

interface TrainingExperiment {
  experimentId: string;
  modelKey: string;
  datasetPath: string;
  status: string;
  currentEpoch: number;
  totalEpochs: number;
  bestLoss: number | null;
  bestCheckpoint: string | null;
  hardware?: { device?: string; cuda_available?: boolean; torch_version?: string };
  error?: string | null;
  durationSeconds?: number;
  lossHistory?: Array<{ epoch: number; train_loss: number; lr: number }>;
  createdAt?: string;
}

interface DatasetInfo {
  name: string;
  sourceUrl: string;
  license: string;
  status: string;
  imageCount: number;
  labelCount: number;
}

export const TrainingCenterPage: React.FC = () => {
  const [experiments, setExperiments] = useState<TrainingExperiment[]>([]);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [selectedLogs, setSelectedLogs] = useState<string[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [modelKey, setModelKey] = useState("yolov12_dualattn");
  const [datasetPath, setDatasetPath] = useState("datasets/shrimp_pl");
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(4);
  const [imgSize, setImgSize] = useState(640);
  const [learningRate, setLearningRate] = useState(0.001);

  const authHeaders = (): HeadersInit => {
    const token = localStorage.getItem(TOKEN_KEY);
    return {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    };
  };

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [dsRes, expRes] = await Promise.all([
        fetch(`${NODE_API_BASE}/api/datasets`),
        fetch(`${NODE_API_BASE}/api/training`, { headers: authHeaders() }),
      ]);
      if (dsRes.ok) {
        const dsJson = await dsRes.json();
        setDatasets(dsJson.datasets || []);
      }
      if (expRes.ok) {
        const expJson = await expRes.json();
        setExperiments(expJson.experiments || []);
      }
    } catch {
      setError("Could not reach the Express/MongoDB backend. Ensure it is running on port 5000.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleInspectDataset = async () => {
    setSubmitting(true);
    setMessage(null);
    setError(null);
    try {
      const res = await fetch(`${NODE_API_BASE}/api/datasets/inspect`, {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ datasetPath, validateLabels: true }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "Inspection failed");
      setMessage(`Dataset inspection status: ${json.status} (${json.total_images || 0} images found).`);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect dataset.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setMessage(null);
    setError(null);
    try {
      const res = await fetch(`${NODE_API_BASE}/api/training/start`, {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ modelKey, datasetPath, epochs, batchSize, imgSize, learningRate }),
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || "Training could not start (verify dataset exists).");
      } else {
        setMessage(`Training experiment ${json.experimentId} status: ${json.status}`);
      }
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start training.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleViewLogs = async (expId: string) => {
    setSelectedExpId(expId);
    try {
      const res = await fetch(`${NODE_API_BASE}/api/training/${expId}/logs`, { headers: authHeaders() });
      const json = await res.json();
      setSelectedLogs(json.logs || []);
    } catch {
      setSelectedLogs(["Could not load logs."]);
    }
  };

  const handleStop = async (expId: string) => {
    await fetch(`${NODE_API_BASE}/api/training/${expId}/stop`, {
      method: "POST",
      headers: authHeaders(),
    });
    await loadData();
  };

  if (loading) {
    return (
      <div className="py-20 flex justify-center">
        <ShrimpLoader size="md" message="Loading training registry..." />
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 dark:text-white flex items-center gap-2.5">
            <Cpu className="w-6 h-6 text-teal-400" />
            Training Center
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
            Launch real PyTorch training jobs via the FastAPI ML service. No simulated epochs or fabricated losses.
          </p>
        </div>
        <button
          onClick={loadData}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-300 dark:border-white/15 px-4 py-2 text-sm font-medium hover:bg-slate-100 dark:hover:bg-white/5 transition"
        >
          <RefreshCw className="w-4 h-4" />
          Refresh
        </button>
      </div>

      {message && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-700 dark:text-emerald-300">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-800 dark:text-amber-300">
          {error}
        </div>
      )}

      {/* Dataset Registry */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-2xl border border-slate-200 dark:border-white/10 bg-white dark:bg-navy-900/70 p-6 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-semibold flex items-center gap-2">
            <Database className="w-5 h-5 text-aqua-400" />
            Verified Dataset Candidates
          </h2>
          <button
            disabled={submitting}
            onClick={handleInspectDataset}
            className="rounded-xl bg-teal-600 hover:bg-teal-500 text-white px-4 py-2 text-xs font-semibold transition disabled:opacity-60"
          >
            Inspect Local Dataset
          </button>
        </div>

        <div className="grid md:grid-cols-2 gap-4">
          {datasets.map((ds) => (
            <div key={ds.name} className="rounded-xl border border-slate-200 dark:border-white/10 p-4 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-sm">{ds.name}</span>
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-200 dark:bg-white/10">
                  {ds.status}
                </span>
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 break-all">{ds.sourceUrl}</div>
              <div className="text-xs text-slate-500 dark:text-slate-400">
                License: {ds.license} • Images: <strong>{ds.imageCount}</strong> • Labels: <strong>{ds.labelCount}</strong>
              </div>
            </div>
          ))}
        </div>
      </motion.section>

      {/* Start Training Form */}
      <form
        onSubmit={handleStartTraining}
        className="rounded-2xl border border-slate-200 dark:border-white/10 bg-white dark:bg-navy-900/70 p-6 space-y-4"
      >
        <h2 className="text-lg font-semibold flex items-center gap-2">
          <Activity className="w-5 h-5 text-emerald-400" />
          New Training Experiment
        </h2>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Model Architecture</span>
            <select
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            >
              <option value="yolov12_dualattn">YOLOv12-DualAttn</option>
              <option value="rtdetr_swindconv">RT-DETR-SwinDConv</option>
              <option value="baseline_convfpn">Baseline Conv-FPN</option>
            </select>
          </label>
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Dataset Path</span>
            <input
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            />
          </label>
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Epochs</span>
            <input
              type="number"
              min={1}
              max={500}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            />
          </label>
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Batch Size</span>
            <input
              type="number"
              min={1}
              max={64}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            />
          </label>
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Image Size</span>
            <input
              type="number"
              min={128}
              max={1280}
              value={imgSize}
              onChange={(e) => setImgSize(Number(e.target.value))}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            />
          </label>
          <label className="text-xs space-y-1">
            <span className="text-slate-500 dark:text-slate-400">Learning Rate</span>
            <input
              type="number"
              step="0.0001"
              value={learningRate}
              onChange={(e) => setLearningRate(Number(e.target.value))}
              className="w-full rounded-xl border border-slate-300 dark:border-white/15 bg-transparent px-3 py-2 text-sm"
            />
          </label>
        </div>
        <button
          disabled={submitting}
          type="submit"
          className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white px-5 py-2.5 text-sm font-semibold transition disabled:opacity-60"
        >
          <Play className="w-4 h-4" />
          Start Real Training Job
        </button>
      </form>

      {/* Experiment History */}
      <section className="rounded-2xl border border-slate-200 dark:border-white/10 bg-white dark:bg-navy-900/70 p-6 space-y-4">
        <h2 className="text-lg font-semibold">Experiment History</h2>
        {experiments.length === 0 ? (
          <p className="text-sm text-slate-500 dark:text-slate-400">
            No training experiments recorded yet. Download the PL-Detection dataset and launch an experiment above.
          </p>
        ) : (
          <div className="space-y-3">
            {experiments.map((exp) => (
              <div
                key={exp.experimentId}
                className="rounded-xl border border-slate-200 dark:border-white/10 p-4 flex flex-wrap items-center justify-between gap-3"
              >
                <div className="space-y-1">
                  <div className="font-mono text-xs text-teal-500">{exp.experimentId}</div>
                  <div className="text-sm font-semibold">
                    {exp.modelKey} • Epoch {exp.currentEpoch}/{exp.totalEpochs}
                  </div>
                  <div className="text-xs text-slate-500 dark:text-slate-400">
                    Status: <strong>{exp.status}</strong> • Device: {exp.hardware?.device || "cpu"}
                    {exp.bestLoss !== null ? ` • Best loss: ${exp.bestLoss}` : ""}
                  </div>
                  {exp.error && <div className="text-xs text-amber-500">{exp.error}</div>}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => handleViewLogs(exp.experimentId)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-white/15 px-3 py-1.5 text-xs hover:bg-slate-100 dark:hover:bg-white/5"
                  >
                    <Terminal className="w-3.5 h-3.5" />
                    Logs
                  </button>
                  {exp.status === "running" && (
                    <button
                      onClick={() => handleStop(exp.experimentId)}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600/20 text-rose-400 px-3 py-1.5 text-xs hover:bg-rose-600/30"
                    >
                      <Square className="w-3.5 h-3.5" />
                      Stop
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}

        {selectedExpId && (
          <div className="mt-4 rounded-xl bg-slate-950 text-emerald-300 p-4 font-mono text-xs max-h-64 overflow-y-auto space-y-1">
            <div className="text-slate-400 mb-2">Logs for {selectedExpId}</div>
            {selectedLogs.length === 0 ? (
              <div>No log lines available.</div>
            ) : (
              selectedLogs.map((line, i) => <div key={i}>{line}</div>)
            )}
          </div>
        )}
      </section>
    </div>
  );
};
