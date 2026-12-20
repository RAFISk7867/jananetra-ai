import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Eye,
  Play,
  SlidersHorizontal,
  Sparkles,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { AnimatedShrimpDemo } from "../components/AnimatedShrimpDemo";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { AIScanOverlay } from "../components/cinematic/AIScanOverlay";
import { AnimatedMetric } from "../components/cinematic/AnimatedMetric";
import { useAuth } from "../context/AuthContext";
import { apiRequest, ApiError, resolveMediaUrl } from "../lib/api";

interface ModelStatusItem {
  model_key: "yolov12_dualattn" | "rtdetr_swindconv";
  display_name: string;
  architecture_family: string;
  weights_loaded: boolean;
  status: string;
  checkpoint_path: string;
  missing_requirements: string[];
}

interface UploadedImage {
  id: string;
  original_filename: string;
  content_type: string;
  file_size_bytes: number;
  width: number;
  height: number;
  image_url: string;
}

interface DetectionResultDetail {
  job_id: string;
  status: string;
  model_key: string;
  model_display_name: string;
  confidence_threshold: number;
  iou_threshold: number;
  small_object_tiling: boolean;
  image_id: string;
  original_filename: string;
  original_image_url: string;
  annotated_image_url: string | null;
  shrimp_count: number;
  mean_confidence: number | null;
  min_confidence: number | null;
  max_confidence: number | null;
  inference_time_ms: number;
  preprocessing_time_ms: number;
  image_width: number;
  image_height: number;
  boxes: {
    id: string;
    class_name: string;
    confidence: number;
    x_min: number;
    y_min: number;
    x_max: number;
    y_max: number;
    area_px: number;
  }[];
}

export const DetectionPage: React.FC = () => {
  const { user } = useAuth();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [tab, setTab] = useState<"live" | "sample">("live");
  const [models, setModels] = useState<ModelStatusItem[]>([]);
  const [selectedModel, setSelectedModel] = useState<"yolov12_dualattn" | "rtdetr_swindconv">(
    user?.default_model || "yolov12_dualattn"
  );
  const [confThreshold, setConfThreshold] = useState<number>(user?.default_confidence || 0.35);
  const [iouThreshold, setIouThreshold] = useState<number>(0.45);
  const [enableTiling, setEnableTiling] = useState<boolean>(true);
  const [macroPartMerge, setMacroPartMerge] = useState<boolean>(false);

  const [uploadedImage, setUploadedImage] = useState<UploadedImage | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<DetectionResultDetail | null>(null);
  const [viewMode, setViewMode] = useState<"annotated" | "original" | "split">("split");
  const [zoom, setZoom] = useState<number>(1);

  const [loaderMsg, setLoaderMsg] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [weightsMissingDetail, setWeightsMissingDetail] = useState<{
    model_display_name: string;
    checkpoint_path: string;
    message: string;
  } | null>(null);

  useEffect(() => {
    const fetchModels = async () => {
      setLoaderMsg("Preparing detection models...");
      try {
        const list = await apiRequest<ModelStatusItem[]>("/api/models");
        setModels(list);
      } catch (err: any) {
        setErrorBanner(err?.message || "Unable to fetch model status.");
      } finally {
        setLoaderMsg(null);
      }
    };
    fetchModels();
  }, []);

  const currentModelInfo = models.find((m) => m.model_key === selectedModel);

  const handleFileSelected = async (file: File) => {
    setErrorBanner(null);
    setWeightsMissingDetail(null);
    setResult(null);

    const validTypes = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"];
    if (!validTypes.includes(file.type)) {
      setErrorBanner("Unsupported file type. Please upload a JPG, PNG, WebP, BMP, or TIFF image.");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setErrorBanner("Image exceeds the 20 MB upload limit.");
      return;
    }

    const preview = URL.createObjectURL(file);
    setLocalPreviewUrl(preview);
    setLoaderMsg("Verifying uploaded image...");

    try {
      const formData = new FormData();
      formData.append("file", file);
      const uploaded = await apiRequest<UploadedImage>("/api/detection/upload", {
        method: "POST",
        body: formData,
      });
      setUploadedImage(uploaded);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to upload image.");
      setUploadedImage(null);
    } finally {
      setLoaderMsg(null);
    }
  };

  const handleRunInference = async () => {
    if (!uploadedImage) {
      setErrorBanner("Please upload an aquaculture shrimp image first.");
      return;
    }
    setErrorBanner(null);
    setWeightsMissingDetail(null);
    setLoaderMsg("Detecting post-larvae and calculating shrimp count...");

    try {
      const res = await apiRequest<DetectionResultDetail>("/api/detection/predict", {
        method: "POST",
        body: JSON.stringify({
          image_id: uploadedImage.id,
          model_key: selectedModel,
          confidence_threshold: confThreshold,
          iou_threshold: iouThreshold,
          small_object_tiling: enableTiling,
          macro_part_merge: macroPartMerge,
        }),
      });
      setResult(res);
      setViewMode("split");
    } catch (err) {
      if (err instanceof ApiError && err.status === 422 && typeof err.detail === "object" && err.detail) {
        const d = err.detail as any;
        if (d.code === "MODEL_WEIGHTS_MISSING") {
          setWeightsMissingDetail({
            model_display_name: d.model_display_name || selectedModel,
            checkpoint_path: d.checkpoint_path || "",
            message: d.message || err.message,
          });
          return;
        }
      }
      setErrorBanner(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setLoaderMsg(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white">
            Shrimp Detection & Automated Counting
          </h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Upload aquaculture imagery, configure thresholds, and inspect localized detections.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-900 p-1">
          <button
            type="button"
            onClick={() => setTab("live")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition ${
              tab === "live"
                ? "bg-navy-900 text-white dark:bg-aqua-500 dark:text-navy-950"
                : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-800"
            }`}
          >
            Live Model Inference
          </button>
          <button
            type="button"
            onClick={() => setTab("sample")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition inline-flex items-center gap-1.5 ${
              tab === "sample"
                ? "bg-amber-500 text-navy-950"
                : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-800"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            Sample Demo Mode
          </button>
        </div>
      </div>

      {tab === "sample" ? (
        <div className="space-y-4">
          <div className="rounded-xl border border-amber-300 bg-amber-50 dark:bg-amber-950/30 dark:border-amber-700/50 p-4 text-xs text-amber-900 dark:text-amber-200">
            <strong>Separate Sample Demonstration Mode:</strong> This scripted preview illustrates the
            5-stage detection UX on curated reference imagery. It is never mixed with live model
            predictions or persisted into your database detection history.
          </div>
          <AnimatedShrimpDemo />
        </div>
      ) : (
        <div className="grid lg:grid-cols-12 gap-6">
          {/* Left Controls Panel */}
          <div className="lg:col-span-4 space-y-5">
            {/* Upload Box */}
            <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 space-y-4 shadow-sm">
              <h2 className="font-display font-bold text-sm text-navy-900 dark:text-white flex items-center gap-2">
                <Upload className="w-4 h-4 text-aqua-500" />
                1. Aquaculture Image Upload
              </h2>

              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFileSelected(f);
                }}
              />

              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  const f = e.dataTransfer.files?.[0];
                  if (f) handleFileSelected(f);
                }}
                className="cursor-pointer rounded-xl border-2 border-dashed border-slate-300 dark:border-navy-700 hover:border-aqua-500 bg-slate-50/70 dark:bg-navy-950/60 p-6 text-center transition"
              >
                <Upload className="w-7 h-7 text-ocean-500 mx-auto mb-2" />
                <p className="text-xs font-semibold text-navy-900 dark:text-white">
                  Click or drop shrimp image here
                </p>
                <p className="text-[11px] text-slate-500 mt-1">
                  JPG, PNG, WebP, BMP, TIFF • Max 20 MB
                </p>
              </div>

              {uploadedImage && (
                <div className="rounded-xl bg-slate-50 dark:bg-navy-950 border border-slate-200 dark:border-navy-800 p-3 text-xs space-y-1">
                  <div className="font-semibold text-navy-900 dark:text-white truncate">
                    {uploadedImage.original_filename}
                  </div>
                  <div className="text-slate-500 font-mono text-[11px]">
                    {uploadedImage.width} × {uploadedImage.height}px •{" "}
                    {(uploadedImage.file_size_bytes / 1024).toFixed(1)} KB
                  </div>
                </div>
              )}
            </div>

            {/* Analysis Mode (clean, human-friendly controls) */}
            <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 space-y-4 shadow-sm">
              <h2 className="font-display font-bold text-sm text-navy-900 dark:text-white flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-aqua-500" />
                2. Analysis Mode
              </h2>

              <div className="space-y-2.5">
                <button
                  type="button"
                  onClick={() => {
                    setSelectedModel("yolov12_dualattn");
                    setConfThreshold(0.35);
                    setIouThreshold(0.45);
                    setEnableTiling(true);
                    setMacroPartMerge(false);
                  }}
                  className={`w-full text-left rounded-xl border p-3.5 transition ${
                    enableTiling && !macroPartMerge
                      ? "border-aqua-500 bg-aqua-50/70 dark:bg-aqua-500/10"
                      : "border-slate-200 dark:border-navy-700 hover:bg-slate-50 dark:hover:bg-navy-800"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-xs text-navy-900 dark:text-white">
                      Standard Hatchery Tray
                    </span>
                    <span className="text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                      Recommended
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                    Best for overhead sampling trays with dense, small post-larvae.
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setSelectedModel("yolov12_dualattn");
                    setConfThreshold(0.75);
                    setIouThreshold(0.20);
                    setEnableTiling(false);
                    setMacroPartMerge(true);
                  }}
                  className={`w-full text-left rounded-xl border p-3.5 transition ${
                    !enableTiling && macroPartMerge
                      ? "border-aqua-500 bg-aqua-50/70 dark:bg-aqua-500/10"
                      : "border-slate-200 dark:border-navy-700 hover:bg-slate-50 dark:hover:bg-navy-800"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-xs text-navy-900 dark:text-white">
                      Close-Up Macro View
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                    Optimized for zoomed-in photos; merges nearby head/eye detections.
                  </div>
                </button>
              </div>

              <button
                type="button"
                onClick={handleRunInference}
                disabled={!uploadedImage || Boolean(loaderMsg)}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-navy-900 dark:bg-aqua-500 py-3 text-sm font-semibold text-white dark:text-navy-950 hover:bg-navy-800 disabled:opacity-50 transition shadow-sm"
              >
                <Play className="w-4 h-4" />
                Run Shrimp Detection
              </button>
            </div>
          </div>

          {/* Right Viewport & Results */}
          <div className="lg:col-span-8 space-y-5">
            {errorBanner && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
                {errorBanner}
              </div>
            )}

            {weightsMissingDetail && (
              <div className="rounded-2xl border border-amber-300 bg-amber-50 dark:bg-amber-950/30 dark:border-amber-700/60 p-5 space-y-3">
                <div className="flex items-start gap-3">
                  <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
                  <div className="space-y-1.5 text-xs text-amber-950 dark:text-amber-100">
                    <h3 className="font-display font-bold text-sm">
                      Trained Weights Required for {weightsMissingDetail.model_display_name}
                    </h3>
                    <p>{weightsMissingDetail.message}</p>
                    <div className="font-mono text-[11px] bg-white/80 dark:bg-navy-950/80 border border-amber-200 dark:border-amber-800 rounded-lg p-2.5">
                      python -m computer_vision.train --model {selectedModel} --dataset ./datasets/shrimp_pl --epochs 50
                    </div>
                    <div className="pt-1">
                      <button
                        type="button"
                        onClick={() => setTab("sample")}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-700 transition"
                      >
                        <Sparkles className="w-3.5 h-3.5" />
                        Open Separate Sample Demonstration
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Main Visual Workspace */}
            <div className="relative min-h-[420px] rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 overflow-hidden shadow-sm flex flex-col">
              {loaderMsg && (
                <ShrimpLoader
                  mode="overlay"
                  size="lg"
                  message={loaderMsg}
                  subMessage={`Model: ${currentModelInfo?.display_name || selectedModel}`}
                />
              )}

              {/* Viewport Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-100 dark:border-navy-800 bg-slate-50/70 dark:bg-navy-950/60">
                <div className="flex items-center gap-2">
                  {(["split", "annotated", "original"] as const).map((vm) => (
                    <button
                      key={vm}
                      type="button"
                      disabled={!result && vm !== "original"}
                      onClick={() => setViewMode(vm)}
                      className={`px-2.5 py-1 rounded-md text-xs font-medium capitalize transition ${
                        viewMode === vm
                          ? "bg-navy-900 text-white dark:bg-aqua-500 dark:text-navy-950"
                          : "text-slate-600 dark:text-slate-300 disabled:opacity-40"
                      }`}
                    >
                      {vm === "split" ? "Original vs Annotated" : vm}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    aria-label="Zoom out"
                    onClick={() => setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)))}
                    className="p-1.5 rounded-lg border border-slate-200 dark:border-navy-700 text-slate-600 dark:text-slate-300"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <span className="font-mono text-xs w-12 text-center">{zoom.toFixed(2)}x</span>
                  <button
                    type="button"
                    aria-label="Zoom in"
                    onClick={() => setZoom((z) => Math.min(2.5, +(z + 0.25).toFixed(2)))}
                    className="p-1.5 rounded-lg border border-slate-200 dark:border-navy-700 text-slate-600 dark:text-slate-300"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>

                  {result?.annotated_image_url && (
                    <a
                      href={resolveMediaUrl(result.annotated_image_url)}
                      download={`jananetra_${result.job_id}.jpg`}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-aqua-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-aqua-500 transition ml-2"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download Output
                    </a>
                  )}
                </div>
              </div>

              {/* Image Display Area */}
              <div className="relative flex-1 p-4 overflow-auto flex items-center justify-center bg-slate-100/60 dark:bg-navy-950/80">
                <AIScanOverlay active={Boolean(loaderMsg)} label={loaderMsg || "Analyzing shrimp imagery..."} />
                {!localPreviewUrl && !uploadedImage ? (
                  <div className="text-center max-w-md py-16 space-y-3">
                    <div className="w-14 h-14 rounded-2xl bg-navy-900/5 dark:bg-white/5 flex items-center justify-center mx-auto">
                      <Upload className="w-6 h-6 text-ocean-600 dark:text-aqua-300" />
                    </div>
                    <h3 className="font-display font-bold text-navy-900 dark:text-white">
                      No image loaded in detection viewport
                    </h3>
                    <p className="text-xs text-slate-500 dark:text-slate-400">
                      Upload a shrimp image on the left to preview, run model inference, inspect
                      bounding boxes, and save to Detection History.
                    </p>
                  </div>
                ) : result && viewMode === "split" ? (
                  <div
                    className="grid md:grid-cols-2 gap-4 w-full transition-transform origin-top"
                    style={{ transform: `scale(${zoom})` }}
                  >
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Original Image
                      </div>
                      <img
                        src={resolveMediaUrl(result.original_image_url)}
                        alt="Original uploaded shrimp"
                        className="w-full rounded-xl border border-slate-200 dark:border-navy-700 object-contain max-h-[380px] bg-black/5"
                      />
                    </div>
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-aqua-600 dark:text-aqua-300">
                        Annotated Output ({result.shrimp_count} detected)
                      </div>
                      <img
                        src={resolveMediaUrl(result.annotated_image_url)}
                        alt="Annotated shrimp detections"
                        className="w-full rounded-xl border border-aqua-400/50 object-contain max-h-[380px] bg-black/5"
                      />
                    </div>
                  </div>
                ) : (
                  <div
                    className="w-full flex justify-center transition-transform origin-top"
                    style={{ transform: `scale(${zoom})` }}
                  >
                    <img
                      src={
                        result && viewMode === "annotated" && result.annotated_image_url
                          ? resolveMediaUrl(result.annotated_image_url)
                          : uploadedImage
                          ? resolveMediaUrl(uploadedImage.image_url)
                          : localPreviewUrl || ""
                      }
                      alt="Shrimp detection preview"
                      className="max-h-[420px] rounded-xl border border-slate-200 dark:border-navy-700 object-contain"
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Inference Result Summary & Bounding Boxes Table */}
            {result && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div className="rounded-xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-4">
                    <div className="text-[11px] text-slate-500">Total Shrimp Count</div>
                    <div className="font-display text-2xl font-bold text-aqua-600 dark:text-aqua-300 mt-1">
                      <AnimatedMetric value={result.shrimp_count} />
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-4">
                    <div className="text-[11px] text-slate-500">Mean Confidence</div>
                    <div className="font-mono text-xl font-bold text-navy-900 dark:text-white mt-1">
                      {result.mean_confidence !== null ? (
                        <AnimatedMetric value={result.mean_confidence * 100} decimals={1} suffix="%" />
                      ) : (
                        "—"
                      )}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-4">
                    <div className="text-[11px] text-slate-500">Model Used</div>
                    <div className="text-sm font-bold text-navy-900 dark:text-white mt-1.5">
                      {result.model_display_name}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-4">
                    <div className="text-[11px] text-slate-500">Inference Time</div>
                    <div className="font-mono text-xl font-bold text-navy-900 dark:text-white mt-1">
                      {result.inference_time_ms.toFixed(1)} ms
                    </div>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-5 shadow-sm">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="font-display font-bold text-sm text-navy-900 dark:text-white">
                      Detected Bounding Boxes ({result.boxes.length})
                    </h3>
                    <Link
                      to={`/app/explainability?imageId=${result.image_id}&model=${result.model_key}`}
                      className="inline-flex items-center gap-1.5 text-xs font-semibold text-ocean-600 dark:text-aqua-300 hover:underline"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      Inspect EigenCAM Map
                    </Link>
                  </div>
                  {result.boxes.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No shrimp exceeded confidence threshold {result.confidence_threshold.toFixed(2)}.
                    </p>
                  ) : (
                    <div className="max-h-56 overflow-y-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-[11px] uppercase text-slate-500 border-b border-slate-200 dark:border-navy-800">
                          <tr>
                            <th className="py-2">#</th>
                            <th className="py-2">Class</th>
                            <th className="py-2">Confidence</th>
                            <th className="py-2">Coordinates (x1, y1, x2, y2)</th>
                            <th className="py-2">Area (px²)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 dark:divide-navy-800 font-mono">
                          {result.boxes.map((b, i) => (
                            <tr key={b.id}>
                              <td className="py-2">{i + 1}</td>
                              <td className="py-2 font-sans">{b.class_name}</td>
                              <td className="py-2 text-aqua-600 dark:text-aqua-300">
                                {(b.confidence * 100).toFixed(1)}%
                              </td>
                              <td className="py-2">
                                [{b.x_min.toFixed(0)}, {b.y_min.toFixed(0)}, {b.x_max.toFixed(0)}, {b.y_max.toFixed(0)}]
                              </td>
                              <td className="py-2">{b.area_px.toFixed(0)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
