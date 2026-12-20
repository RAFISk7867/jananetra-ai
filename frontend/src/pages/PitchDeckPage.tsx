import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Eye,
  FlaskConical,
  Home,
  Layers,
  Maximize2,
  Minimize2,
  Printer,
  Scan,
  ShieldCheck,
  Waves,
} from "lucide-react";
import { JananetraLogo } from "../components/JananetraLogo";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { apiRequest } from "../lib/api";

interface EvalSummary {
  model_key: string;
  dataset_name: string;
  precision_score: number | null;
  recall_score: number | null;
  f1_score: number | null;
  map_50: number | null;
  mean_inference_time_ms: number | null;
}

const TOTAL_SLIDES = 12;

export const PitchDeckPage: React.FC = () => {
  const shouldReduceMotion = useReducedMotion();
  const [slide, setSlide] = useState(0);
  const [initializing, setInitializing] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [evals, setEvals] = useState<EvalSummary[]>([]);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const res = await apiRequest<EvalSummary[]>("/api/models/evaluations", {}, false);
        if (active) setEvals(res);
      } catch {
        // Public pitch deck works even if backend is offline or unauthenticated
      } finally {
        if (active) setInitializing(false);
      }
    };
    init();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" || e.key === " ") {
        e.preventDefault();
        setSlide((s) => Math.min(TOTAL_SLIDES - 1, s + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSlide((s) => Math.max(0, s - 1));
      } else if (e.key === "Home") {
        setSlide(0);
      } else if (e.key === "End") {
        setSlide(TOTAL_SLIDES - 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const toggleFullscreen = async () => {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen().catch(() => {});
      setIsFullscreen(true);
    } else {
      await document.exitFullscreen().catch(() => {});
      setIsFullscreen(false);
    }
  };

  if (initializing) {
    return (
      <ShrimpLoader
        mode="fullscreen"
        size="lg"
        message="Initializing Jananetra AI Pitch Deck..."
      />
    );
  }

  const latestYolo = evals.find((e) => e.model_key === "yolov12_dualattn");
  const latestRtdetr = evals.find((e) => e.model_key === "rtdetr_swindconv");

  const slides: { title: string; subtitle: string; render: () => React.ReactNode }[] = [
    // Slide 1 — Cover
    {
      title: "Cover",
      subtitle: "Jananetra AI",
      render: () => (
        <div className="grid lg:grid-cols-12 gap-10 items-center h-full">
          <div className="lg:col-span-7 space-y-6">
            <JananetraLogo size={52} lightText showTagline />
            <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight leading-tight text-white">
              Precision Vision for{" "}
              <span className="text-aqua-300">Smarter Aquaculture.</span>
            </h1>
            <p className="text-base sm:text-lg text-slate-200 max-w-xl leading-relaxed">
              Deep-learning post-larval shrimp detection, automated counting, model benchmarking,
              and EigenCAM visual explainability built for commercial hatcheries and marine research.
            </p>
            <div className="flex flex-wrap gap-3 pt-2 text-xs font-mono text-aqua-300">
              <span className="rounded-full border border-aqua-400/30 bg-aqua-500/10 px-3 py-1">
                YOLOv12-DualAttn
              </span>
              <span className="rounded-full border border-sky-400/30 bg-sky-500/10 px-3 py-1 text-sky-300">
                RT-DETR-SwinDConv
              </span>
              <span className="rounded-full border border-white/20 bg-white/5 px-3 py-1 text-slate-200">
                EigenCAM Explainability
              </span>
            </div>
          </div>
          <div className="lg:col-span-5">
            <div className="rounded-2xl overflow-hidden border border-white/15 shadow-elevated bg-navy-900">
              <img
                src="/images/shrimp/shrimp-macro-1.jpg"
                alt="Translucent shrimp specimen"
                className="w-full h-72 sm:h-80 object-cover"
              />
              <div className="p-4 text-xs text-slate-300 border-t border-white/10">
                Post-larval optical inspection in aquaculture water environments
              </div>
            </div>
          </div>
        </div>
      ),
    },
    // Slide 2 — The Problem
    {
      title: "The Problem",
      subtitle: "Manual Post-Larval Shrimp Inspection & Counting",
      render: () => (
        <div className="grid lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-5">
            <span className="text-xs font-mono uppercase tracking-widest text-rose-300">
              02 • Operational Bottleneck
            </span>
            <h2 className="font-display text-3xl sm:text-4xl font-bold text-white">
              Manual shrimp counting is slow, fatiguing, and prone to error.
            </h2>
            <div className="grid sm:grid-cols-2 gap-4 pt-2">
              {[
                {
                  h: "Visual Fatigue & Human Error",
                  p: "Translucent millimeter-scale post-larvae strain technicians counting hundreds of specimens per scoop.",
                },
                {
                  h: "Volumetric Guesswork",
                  p: "Sample-cup extrapolations introduce wide variance between estimated and delivered counts.",
                },
                {
                  h: "Larval Handling Stress",
                  p: "Extended manual inspection outside aerated hatchery tanks reduces post-larval survival.",
                },
                {
                  h: "Zero Visual Audit Trail",
                  p: "No timestamped annotated evidence exists to verify counts between hatcheries and buyers.",
                },
              ].map((card) => (
                <div key={card.h} className="rounded-xl border border-white/15 bg-navy-900/80 p-4">
                  <h3 className="font-semibold text-sm text-aqua-300">{card.h}</h3>
                  <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">{card.p}</p>
                </div>
              ))}
            </div>
          </div>
          <div className="lg:col-span-5">
            <img
              src="/images/shrimp/shrimp-vannamei-1.jpg"
              alt="Dense shrimp batch"
              className="w-full h-72 object-cover rounded-2xl border border-white/15"
            />
          </div>
        </div>
      ),
    },
    // Slide 3 — Why It Matters
    {
      title: "Why It Matters",
      subtitle: "Impact of Accurate Counting in Aquaculture",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            03 • Aquaculture Economics &amp; Biology
          </span>
          <h2 className="font-display text-3xl sm:text-4xl font-bold text-white max-w-3xl">
            Every stocking decision cascades across feed conversion, water quality, and yield.
          </h2>
          <div className="grid md:grid-cols-3 gap-5 pt-2">
            {[
              {
                title: "Accurate Feed Calibration",
                desc: "Overestimating pond biomass wastes expensive starter feed and degrades pond water quality; underestimating stunts larval growth.",
              },
              {
                title: "Optimal Stocking Density",
                desc: "Reliable PL counts enable balanced pond stocking, mitigating overcrowding stress and disease transmission risk.",
              },
              {
                title: "Transparent Hatchery Commerce",
                desc: "Auditable image-backed counts strengthen trust between hatcheries, nurseries, and commercial grow-out farms.",
              },
            ].map((item) => (
              <div key={item.title} className="rounded-2xl border border-white/15 bg-navy-900/85 p-6 space-y-2">
                <CheckCircle2 className="w-6 h-6 text-aqua-400" />
                <h3 className="font-display font-bold text-lg text-white">{item.title}</h3>
                <p className="text-sm text-slate-300 leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      ),
    },
    // Slide 4 — Our Solution
    {
      title: "Our Solution",
      subtitle: "Introducing Jananetra AI",
      render: () => (
        <div className="grid lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-6 space-y-5">
            <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
              04 • The Platform
            </span>
            <h2 className="font-display text-3xl sm:text-4xl font-bold text-white">
              Jananetra AI automates post-larval detection with scientific transparency.
            </h2>
            <p className="text-sm sm:text-base text-slate-200 leading-relaxed">
              An integrated full-stack platform combining small-object deep-learning detectors,
              automated counting, side-by-side model comparison, EigenCAM visual attribution, and
              persistent batch analytics.
            </p>
            <ul className="space-y-2.5 text-sm text-slate-200">
              <li>• Dual PyTorch detectors: YOLOv12-DualAttn &amp; RT-DETR-SwinDConv</li>
              <li>• Aquaculture CLAHE contrast enhancement &amp; overlapping 640px tiling</li>
              <li>• Auditable PostgreSQL/SQLite persistence and downloadable annotated outputs</li>
            </ul>
          </div>
          <div className="lg:col-span-6">
            <img
              src="/images/shrimp/shrimp-palaemon-elegans-6.jpg"
              alt="Live translucent shrimp"
              className="w-full h-72 object-cover rounded-2xl border border-aqua-400/30 shadow-elevated"
            />
          </div>
        </div>
      ),
    },
    // Slide 5 — How It Works
    {
      title: "How It Works",
      subtitle: "6-Stage Computer Vision Pipeline",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            05 • End-to-End Architecture
          </span>
          <h2 className="font-display text-3xl font-bold text-white">
            From tray capture to verified count and explainability map
          </h2>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {[
              { n: "01", title: "Image Acquisition", desc: "Validated tray or microscope upload (JPG/PNG/WebP/TIFF).", icon: Scan },
              { n: "02", title: "Preprocessing", desc: "LAB-CLAHE clarity enhancement + overlapping tile slicing.", icon: Layers },
              { n: "03", title: "Deep Learning Detection", desc: "YOLOv12-DualAttn or RT-DETR-SwinDConv inference.", icon: Cpu },
              { n: "04", title: "Shrimp Counting", desc: "Cross-tile NMS merging & confidence threshold filtering.", icon: CheckCircle2 },
              { n: "05", title: "Explainability", desc: "SVD EigenCAM projection over spatial feature layers.", icon: Eye },
              { n: "06", title: "Results & History", desc: "Annotated exports, box coordinates, and trend analytics.", icon: ShieldCheck },
            ].map((st) => {
              const Icon = st.icon;
              return (
                <div key={st.n} className="rounded-xl border border-white/15 bg-navy-900/80 p-5">
                  <div className="flex items-center justify-between mb-2">
                    <Icon className="w-5 h-5 text-aqua-300" />
                    <span className="font-mono text-xs text-slate-400">{st.n}</span>
                  </div>
                  <h3 className="font-bold text-white text-sm">{st.title}</h3>
                  <p className="text-xs text-slate-300 mt-1">{st.desc}</p>
                </div>
              );
            })}
          </div>
        </div>
      ),
    },
    // Slide 6 — Technology
    {
      title: "Technology",
      subtitle: "YOLOv12-DualAttn, RT-DETR-SwinDConv & EigenCAM",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            06 • Core Deep-Learning Stack
          </span>
          <h2 className="font-display text-3xl font-bold text-white">
            Purpose-built neural architectures for small translucent objects
          </h2>
          <div className="grid md:grid-cols-3 gap-5">
            <div className="rounded-2xl border border-aqua-400/30 bg-navy-900/90 p-6 space-y-2">
              <div className="font-mono text-xs text-aqua-300">DETECTOR A</div>
              <h3 className="font-display text-xl font-bold text-white">YOLOv12-DualAttn</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                R-ELAN backbone with Spatial-Channel Dual Attention and high-resolution P2/P3/P4
                pyramid preserving tiny post-larval features.
              </p>
            </div>
            <div className="rounded-2xl border border-sky-400/30 bg-navy-900/90 p-6 space-y-2">
              <div className="font-mono text-xs text-sky-300">DETECTOR B</div>
              <h3 className="font-display text-xl font-bold text-white">RT-DETR-SwinDConv</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Shifted-window attention + depthwise separable convolutions paired with an
                AIFI/CCFF hybrid encoder and 150-query transformer decoder.
              </p>
            </div>
            <div className="rounded-2xl border border-white/20 bg-navy-900/90 p-6 space-y-2">
              <div className="font-mono text-xs text-teal-200">INTERPRETABILITY</div>
              <h3 className="font-display text-xl font-bold text-white">EigenCAM (SVD)</h3>
              <p className="text-xs text-slate-300 leading-relaxed">
                Hooks <code>neck.p3_out</code> and <code>encoder.ccff_p3</code> to extract principal
                spatial activation maps without heuristic approximations.
              </p>
            </div>
          </div>
        </div>
      ),
    },
    // Slide 7 — Product Demonstration
    {
      title: "Product Demonstration",
      subtitle: "Upload, Detect, Count & Compare",
      render: () => (
        <div className="grid lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-6 space-y-4">
            <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
              07 • Live Software Experience
            </span>
            <h2 className="font-display text-3xl font-bold text-white">
              Designed like commercial scientific instrumentation
            </h2>
            <ul className="space-y-3 text-sm text-slate-200">
              <li>• Validated drag-and-drop upload with zoomable original vs. annotated views</li>
              <li>• Signature 360° rotating prawn loader communicating real processing stages</li>
              <li>• Per-detection confidence table, count badge, and one-click JPEG export</li>
              <li>• Searchable Detection History &amp; Recharts longitudinal analytics</li>
            </ul>
          </div>
          <div className="lg:col-span-6">
            <div className="rounded-2xl border border-white/15 bg-navy-900 p-5 flex flex-col items-center">
              <img
                src="/images/shrimp/shrimp-macro-2.jpg"
                alt="Macro shrimp inspection preview"
                className="w-full h-56 object-cover rounded-xl mb-4"
              />
              <div className="text-xs text-slate-300 text-center">
                Interactive live workspace available at <code className="text-aqua-300">/app/detect</code>
              </div>
            </div>
          </div>
        </div>
      ),
    },
    // Slide 8 — Evaluation (Scientifically Honest)
    {
      title: "Evaluation",
      subtitle: "Measured Metrics & Methodology",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            08 • Scientific Validation Protocol
          </span>
          <h2 className="font-display text-3xl font-bold text-white">
            Zero fabricated benchmarks — metrics computed strictly on labeled data
          </h2>
          <p className="text-sm text-slate-300 max-w-3xl">
            Our evaluation engine calculates Precision, Recall, F1-score, mAP@0.50, mAP@0.50:0.95,
            and Confusion Matrices directly from model predictions against YOLO/COCO ground truth.
          </p>
          <div className="rounded-2xl border border-white/15 bg-navy-900/90 p-5 overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead className="border-b border-white/15 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 px-3">Precision</th>
                  <th className="py-2 px-3">Recall</th>
                  <th className="py-2 px-3">F1-Score</th>
                  <th className="py-2 px-3">mAP@0.50</th>
                  <th className="py-2 px-3">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/10 font-mono">
                <tr>
                  <td className="py-3 pr-4 font-sans font-semibold text-white">YOLOv12-DualAttn</td>
                  <td className="py-3 px-3">{latestYolo?.precision_score != null ? `${(latestYolo.precision_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestYolo?.recall_score != null ? `${(latestYolo.recall_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestYolo?.f1_score != null ? `${(latestYolo.f1_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestYolo?.map_50 != null ? `${(latestYolo.map_50 * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestYolo?.mean_inference_time_ms != null ? `${latestYolo.mean_inference_time_ms} ms` : "Not evaluated"}</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-sans font-semibold text-white">RT-DETR-SwinDConv</td>
                  <td className="py-3 px-3">{latestRtdetr?.precision_score != null ? `${(latestRtdetr.precision_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestRtdetr?.recall_score != null ? `${(latestRtdetr.recall_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestRtdetr?.f1_score != null ? `${(latestRtdetr.f1_score * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestRtdetr?.map_50 != null ? `${(latestRtdetr.map_50 * 100).toFixed(2)}%` : "Not evaluated"}</td>
                  <td className="py-3 px-3">{latestRtdetr?.mean_inference_time_ms != null ? `${latestRtdetr.mean_inference_time_ms} ms` : "Not evaluated"}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      ),
    },
    // Slide 9 — Applications
    {
      title: "Applications",
      subtitle: "Where Jananetra AI Operates",
      render: () => (
        <div className="grid lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-5">
            <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
              09 • Deployment Environments
            </span>
            <h2 className="font-display text-3xl font-bold text-white">
              Built for hatcheries, farms, and marine research institutes
            </h2>
            <div className="grid sm:grid-cols-2 gap-4">
              {[
                { t: "Commercial Hatcheries", d: "Rapid pre-packing PL10–PL15 verification trays." },
                { t: "Aquaculture Operations", d: "Accurate nursery and grow-out pond stocking audits." },
                { t: "Research Institutions", d: "Reproducible ablation across CNN & Transformer detectors." },
                { t: "Connected Camera Systems", d: "FastAPI REST integration for automated overhead rigs." },
              ].map((a) => (
                <div key={a.t} className="rounded-xl border border-white/15 bg-navy-900/80 p-4">
                  <h3 className="font-semibold text-sm text-aqua-300">{a.t}</h3>
                  <p className="text-xs text-slate-300 mt-1">{a.d}</p>
                </div>
              ))}
            </div>
          </div>
          <div className="lg:col-span-5">
            <img
              src="/images/shrimp/shrimp-pond-6.jpg"
              alt="Commercial aquaculture cages"
              className="w-full h-72 object-cover rounded-2xl border border-white/15"
            />
          </div>
        </div>
      ),
    },
    // Slide 10 — Business Opportunity
    {
      title: "Business Opportunity",
      subtitle: "Commercialization & Revenue Architecture",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            10 • Business Model
          </span>
          <h2 className="font-display text-3xl font-bold text-white">
            Flexible commercialization pathways for aquaculture stakeholders
          </h2>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                title: "SaaS Subscriptions",
                desc: "Tiered cloud workspace access for hatcheries and farms based on monthly batch volume.",
              },
              {
                title: "Hatchery Licensing",
                desc: "On-premise workstation licenses for low-connectivity coastal hatchery facilities.",
              },
              {
                title: "Enterprise Deployments",
                desc: "Multi-site PostgreSQL clusters with centralized QA reporting and role-based access.",
              },
              {
                title: "Custom Integrations",
                desc: "API and hardware camera calibration services for automated sorting and counting lines.",
              },
            ].map((b) => (
              <div key={b.title} className="rounded-2xl border border-white/15 bg-navy-900/85 p-6 space-y-2">
                <Waves className="w-5 h-5 text-aqua-400" />
                <h3 className="font-display font-bold text-base text-white">{b.title}</h3>
                <p className="text-xs text-slate-300 leading-relaxed">{b.desc}</p>
              </div>
            ))}
          </div>
        </div>
      ),
    },
    // Slide 11 — Roadmap
    {
      title: "Roadmap",
      subtitle: "Product Execution Milestones",
      render: () => (
        <div className="space-y-6">
          <span className="text-xs font-mono uppercase tracking-widest text-aqua-300">
            11 • Strategic Execution
          </span>
          <h2 className="font-display text-3xl font-bold text-white">
            Disciplined progression from architecture to commercial deployment
          </h2>
          <div className="grid sm:grid-cols-5 gap-3 pt-2">
            {[
              { stage: "Phase 1", title: "Prototype", desc: "End-to-end platform, PyTorch adapters, auth, DB, and EigenCAM." },
              { stage: "Phase 2", title: "Model Validation", desc: "Train & benchmark YOLOv12-DualAttn vs RT-DETR-SwinDConv on curated PL datasets." },
              { stage: "Phase 3", title: "Pilot Testing", desc: "Controlled hatchery tray validation alongside manual ground-truth counts." },
              { stage: "Phase 4", title: "Product Refinement", desc: "Lighting calibration, edge optimization, and multi-user batch workflows." },
              { stage: "Phase 5", title: "Commercial Deployment", desc: "Production rollout across partner hatcheries and research laboratories." },
            ].map((r, i) => (
              <div
                key={r.stage}
                className={`rounded-xl border p-4 space-y-2 ${
                  i === 0
                    ? "border-aqua-400 bg-aqua-500/15"
                    : "border-white/15 bg-navy-900/80"
                }`}
              >
                <div className="font-mono text-[11px] text-aqua-300">{r.stage}</div>
                <h3 className="font-display font-bold text-sm text-white">{r.title}</h3>
                <p className="text-xs text-slate-300 leading-relaxed">{r.desc}</p>
              </div>
            ))}
          </div>
        </div>
      ),
    },
    // Slide 12 — Closing
    {
      title: "Closing",
      subtitle: "Jananetra AI",
      render: () => (
        <div className="flex flex-col items-center justify-center text-center space-y-6 py-8">
          <JananetraLogo size={64} lightText />
          <h2 className="font-display text-4xl sm:text-5xl font-extrabold text-white max-w-3xl leading-tight">
            &ldquo;Bringing Precision Vision to Aquaculture.&rdquo;
          </h2>
          <p className="text-slate-300 max-w-xl text-sm sm:text-base">
            Thank you for exploring Jananetra AI. Launch the platform workspace to upload shrimp
            imagery, inspect model architectures, and run verifiable analysis.
          </p>
          <div className="flex flex-wrap justify-center gap-4 pt-2">
            <Link
              to="/app/detect"
              className="inline-flex items-center gap-2 rounded-xl bg-aqua-500 px-6 py-3 text-sm font-semibold text-navy-950 hover:bg-aqua-400 transition"
            >
              Launch Platform Workspace
              <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/"
              className="inline-flex items-center gap-2 rounded-xl border border-white/25 px-6 py-3 text-sm font-semibold text-white hover:bg-white/10 transition"
            >
              Return to Home
            </Link>
          </div>
        </div>
      ),
    },
  ];

  const current = slides[slide];

  return (
    <div className="min-h-screen bg-navy-950 text-white flex flex-col justify-between overflow-hidden">
      {/* Top Presentation Controls */}
      <header className="print:hidden flex items-center justify-between px-4 sm:px-8 h-14 border-b border-white/10 bg-navy-950/90 backdrop-blur-md">
        <div className="flex items-center gap-4">
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-300 hover:text-white transition"
          >
            <Home className="w-4 h-4" />
            Home
          </Link>
          <span className="text-slate-600">|</span>
          <span className="text-xs font-mono text-aqua-300">
            Slide {slide + 1} / {TOTAL_SLIDES} — {current.title}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 px-3 py-1.5 text-xs text-slate-200 hover:bg-white/10 transition"
          >
            <Printer className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Export PDF</span>
          </button>
          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label="Toggle fullscreen"
            className="p-1.5 rounded-lg border border-white/15 text-slate-200 hover:bg-white/10 transition"
          >
            {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Main Slide Stage */}
      <main className="flex-1 flex items-center justify-center px-4 sm:px-10 py-8">
        <div className="w-full max-w-6xl">
          <AnimatePresence mode="wait">
            <motion.div
              key={slide}
              initial={shouldReduceMotion ? false : { opacity: 0, x: 18 }}
              animate={{ opacity: 1, x: 0 }}
              exit={shouldReduceMotion ? undefined : { opacity: 0, x: -18 }}
              transition={{ duration: 0.28 }}
              className="rounded-3xl border border-white/15 bg-gradient-to-br from-navy-900 via-navy-900 to-ocean-600/35 p-6 sm:p-10 lg:p-12 shadow-elevated min-h-[460px] flex flex-col justify-center"
            >
              {current.render()}
            </motion.div>
          </AnimatePresence>
        </div>
      </main>

      {/* Bottom Progress & Navigation */}
      <footer className="print:hidden px-4 sm:px-8 py-4 border-t border-white/10 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={() => setSlide((s) => Math.max(0, s - 1))}
          disabled={slide === 0}
          className="inline-flex items-center gap-1.5 rounded-xl border border-white/15 px-4 py-2 text-xs font-semibold text-white hover:bg-white/10 disabled:opacity-35 transition"
        >
          <ChevronLeft className="w-4 h-4" />
          Previous
        </button>

        <div className="flex items-center gap-1.5 overflow-x-auto py-1">
          {slides.map((s, idx) => (
            <button
              key={s.title}
              type="button"
              aria-label={`Go to slide ${idx + 1}: ${s.title}`}
              onClick={() => setSlide(idx)}
              className={`h-2 rounded-full transition-all ${
                idx === slide
                  ? "w-7 bg-aqua-400"
                  : idx < slide
                  ? "w-2.5 bg-ocean-400"
                  : "w-2 bg-white/20 hover:bg-white/40"
              }`}
            />
          ))}
        </div>

        <button
          type="button"
          onClick={() => setSlide((s) => Math.min(TOTAL_SLIDES - 1, s + 1))}
          disabled={slide === TOTAL_SLIDES - 1}
          className="inline-flex items-center gap-1.5 rounded-xl bg-aqua-500 px-4 py-2 text-xs font-semibold text-navy-950 hover:bg-aqua-400 disabled:opacity-35 transition"
        >
          Next
          <ChevronRight className="w-4 h-4" />
        </button>
      </footer>
    </div>
  );
};
