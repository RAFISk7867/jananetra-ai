import React, { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, Download, Eye, Upload } from "lucide-react";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { apiRequest, ApiError, resolveMediaUrl } from "../lib/api";

interface EigenCAMRecord {
  id: string;
  image_id: string;
  model_key: string;
  target_layer: string;
  original_image_url: string;
  heatmap_url: string;
  overlay_url: string;
  generation_time_ms: number;
  activation_summary: string;
  created_at: string;
}

export const ExplainabilityPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [imageId, setImageId] = useState<string>(searchParams.get("imageId") || "");
  const [modelKey, setModelKey] = useState<"yolov12_dualattn" | "rtdetr_swindconv">(
    (searchParams.get("model") as any) || "yolov12_dualattn"
  );
  const [currentResult, setCurrentResult] = useState<EigenCAMRecord | null>(null);
  const [history, setHistory] = useState<EigenCAMRecord[]>([]);
  const [loadingMsg, setLoadingMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [missingWeightsInfo, setMissingWeightsInfo] = useState<string | null>(null);

  useEffect(() => {
    const loadHistory = async () => {
      try {
        const items = await apiRequest<EigenCAMRecord[]>("/api/explainability/history");
        setHistory(items);
        if (items.length > 0 && !currentResult) {
          setCurrentResult(items[0]);
        }
      } catch {
        // ignore initial empty
      }
    };
    loadHistory();
  }, []);

  const handleUpload = async (file: File) => {
    setErrorMsg(null);
    setMissingWeightsInfo(null);
    setLoadingMsg("Verifying uploaded image for EigenCAM...");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const uploaded = await apiRequest<{ id: string }>("/api/detection/upload", {
        method: "POST",
        body: fd,
      });
      setImageId(uploaded.id);
    } catch (err: any) {
      setErrorMsg(err?.message || "Image upload failed.");
    } finally {
      setLoadingMsg(null);
    }
  };

  const handleGenerate = async () => {
    if (!imageId.trim()) {
      setErrorMsg("Upload an image or provide an uploaded image ID first.");
      return;
    }
    setErrorMsg(null);
    setMissingWeightsInfo(null);
    setLoadingMsg("Generating explainability map...");

    try {
      const res = await apiRequest<EigenCAMRecord>("/api/explainability/eigencam", {
        method: "POST",
        body: JSON.stringify({ image_id: imageId.trim(), model_key: modelKey }),
      });
      setCurrentResult(res);
      setHistory((prev) => [res, ...prev]);
    } catch (err) {
      if (err instanceof ApiError && err.status === 422 && typeof err.detail === "object" && err.detail) {
        const d = err.detail as any;
        setMissingWeightsInfo(d.message || err.message);
        return;
      }
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate EigenCAM map.");
    } finally {
      setLoadingMsg(null);
    }
  };

  const handleDownloadImage = async (rec: EigenCAMRecord) => {
    try {
      const response = await fetch(resolveMediaUrl(rec.overlay_url));
      if (!response.ok) throw new Error("Failed to fetch overlay image.");
      const blob = await response.blob();
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `jananetra_eigencam_overlay_${rec.id}.jpg`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not download overlay image.");
    }
  };

  const handleDownloadPdf = (rec: EigenCAMRecord) => {
    const win = window.open("", "_blank", "width=960,height=720");
    if (!win) {
      setErrorMsg("Please allow pop-ups in your browser to export the EigenCAM PDF.");
      return;
    }
    const origUrl = resolveMediaUrl(rec.original_image_url);
    const hmUrl = resolveMediaUrl(rec.heatmap_url);
    const ovUrl = resolveMediaUrl(rec.overlay_url);
    win.document.write(`<!DOCTYPE html><html><head><title>Jananetra AI — EigenCAM Report</title>
      <style>
        body { font-family: Arial, sans-serif; color: #0f172a; margin: 32px; }
        h1 { margin: 0 0 6px; font-size: 20px; }
        .meta { color: #475569; font-size: 12px; margin-bottom: 18px; }
        .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 18px; }
        .card { border: 1px solid #cbd5e1; border-radius: 10px; padding: 10px; text-align: center; }
        .card img { width: 100%; max-height: 260px; object-fit: contain; border-radius: 6px; }
        .card h3 { font-size: 12px; margin: 0 0 8px; color: #334155; }
        .summary { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; font-size: 12px; }
      </style></head><body>
      <h1>Jananetra AI — EigenCAM Spatial Explainability Report</h1>
      <div class="meta">Run ID: ${rec.id} &nbsp;|&nbsp; Layer: ${rec.target_layer} &nbsp;|&nbsp; Runtime: ${rec.generation_time_ms.toFixed(1)} ms</div>
      <div class="grid">
        <div class="card"><h3>Original Image</h3><img src="${origUrl}" /></div>
        <div class="card"><h3>EigenCAM Heatmap</h3><img src="${hmUrl}" /></div>
        <div class="card"><h3>Spatial Overlay</h3><img src="${ovUrl}" /></div>
      </div>
      <div class="summary"><strong>Activation Summary:</strong> ${rec.activation_summary}</div>
      <script>window.onload = () => setTimeout(() => window.print(), 400);</script>
      </body></html>`);
    win.document.close();
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white flex items-center gap-2">
          <Eye className="w-6 h-6 text-aqua-500" />
          Visual Explainability — EigenCAM
        </h1>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
          Principal-component SVD projection of architecture-specific PyTorch feature maps
          (<code>neck.p3_out</code> / <code>encoder.ccff_p3</code>).
        </p>
      </div>

      <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm grid md:grid-cols-12 gap-4 items-end">
        <div className="md:col-span-4 space-y-1.5">
          <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            1. Upload Shrimp Image (or paste Image ID)
          </label>
          <div className="flex gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUpload(f);
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-navy-700 px-3 py-2 text-xs font-semibold hover:bg-slate-50 dark:hover:bg-navy-800 shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload
            </button>
            <input
              type="text"
              value={imageId}
              onChange={(e) => setImageId(e.target.value)}
              placeholder="Uploaded image UUID"
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-slate-50 dark:bg-navy-950 px-3 py-2 text-xs font-mono"
            />
          </div>
        </div>

        <div className="md:col-span-4 space-y-1.5">
          <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            2. Architecture &amp; Feature Layer
          </label>
          <select
            value={modelKey}
            onChange={(e) => setModelKey(e.target.value as any)}
            className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-xs"
          >
            <option value="yolov12_dualattn">YOLOv12-DualAttn (layer: neck.p3_out)</option>
            <option value="rtdetr_swindconv">RT-DETR-SwinDConv (layer: encoder.ccff_p3)</option>
          </select>
        </div>

        <div className="md:col-span-4">
          <button
            type="button"
            onClick={handleGenerate}
            disabled={Boolean(loadingMsg)}
            className="w-full rounded-xl bg-navy-900 dark:bg-aqua-500 py-2.5 text-xs font-semibold text-white dark:text-navy-950 hover:bg-navy-800 transition"
          >
            Compute EigenCAM Map
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          {errorMsg}
        </div>
      )}

      {missingWeightsInfo && (
        <div className="rounded-2xl border border-amber-300 bg-amber-50 dark:bg-amber-950/30 dark:border-amber-700/60 p-5 flex items-start gap-3 text-xs text-amber-950 dark:text-amber-100">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-bold text-sm">Genuine EigenCAM Requires Loaded Checkpoints</div>
            <p>{missingWeightsInfo}</p>
            <p className="text-amber-800 dark:text-amber-200">
              Jananetra AI never renders decorative or synthetic heatmaps as model explanations.
            </p>
          </div>
        </div>
      )}

      <div className="relative min-h-[360px] rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 shadow-sm">
        {loadingMsg && <ShrimpLoader mode="overlay" size="lg" message={loadingMsg} />}

        {currentResult ? (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-slate-600 dark:text-slate-300">
                <span className="font-semibold text-navy-900 dark:text-white">
                  {currentResult.model_key}
                </span>{" "}
                • Layer: <code>{currentResult.target_layer}</code> •{" "}
                {currentResult.generation_time_ms.toFixed(1)} ms
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleDownloadImage(currentResult)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-aqua-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-aqua-500 transition"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Image
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadPdf(currentResult)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-navy-900 dark:bg-white/10 px-3 py-1.5 text-xs font-semibold text-white hover:bg-navy-800 transition"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download PDF
                </button>
              </div>
            </div>

            <div className="grid md:grid-cols-3 gap-4">
              {[
                { label: "Original Image", url: currentResult.original_image_url },
                { label: "EigenCAM Heatmap", url: currentResult.heatmap_url },
                { label: "Spatial Overlay", url: currentResult.overlay_url },
              ].map((panel) => (
                <div key={panel.label} className="space-y-1.5">
                  <div className="text-xs font-semibold text-slate-500">{panel.label}</div>
                  <img
                    src={resolveMediaUrl(panel.url)}
                    alt={panel.label}
                    className="w-full h-60 object-contain rounded-xl border border-slate-200 dark:border-navy-700 bg-black/5"
                  />
                </div>
              ))}
            </div>

            <div className="rounded-xl bg-slate-50 dark:bg-navy-950 border border-slate-200 dark:border-navy-800 p-4 text-xs text-slate-700 dark:text-slate-300">
              {currentResult.activation_summary}
            </div>
          </div>
        ) : (
          <div className="h-64 flex flex-col items-center justify-center text-center text-xs text-slate-500 space-y-2">
            <Eye className="w-8 h-8 text-slate-400" />
            <p className="font-semibold text-slate-700 dark:text-slate-200">
              No EigenCAM visualization computed yet
            </p>
            <p className="max-w-md">
              Upload an image and compute EigenCAM with a loaded model checkpoint to inspect
              which anatomical shrimp regions drive spatial feature activations.
            </p>
          </div>
        )}
      </div>

      {history.length > 0 && (
        <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm">
          <h3 className="font-display font-bold text-sm mb-3">Recent EigenCAM Runs</h3>
          <div className="grid sm:grid-cols-3 gap-3">
            {history.slice(0, 6).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setCurrentResult(item)}
                className="text-left rounded-xl border border-slate-200 dark:border-navy-700 p-2.5 hover:border-aqua-500 transition"
              >
                <img
                  src={resolveMediaUrl(item.overlay_url)}
                  alt="EigenCAM history thumbnail"
                  className="w-full h-28 object-cover rounded-lg mb-2"
                />
                <div className="text-[11px] font-mono truncate">{item.target_layer}</div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
