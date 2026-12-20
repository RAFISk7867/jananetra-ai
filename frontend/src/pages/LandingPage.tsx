import React from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Cpu,
  Eye,
  FileSearch,
  FlaskConical,
  Layers,
  Microscope,
  Scan,
  ShieldCheck,
  Sparkles,
  Waves,
} from "lucide-react";
import { JananetraLogo } from "../components/JananetraLogo";
import { AnimatedShrimpDemo } from "../components/AnimatedShrimpDemo";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { OceanParticleField } from "../components/cinematic/OceanParticleField";
import { ShrimpSwarmScene } from "../components/cinematic/ShrimpSwarmScene";
import { SHRIMP_IMAGE_LIBRARY } from "../data/shrimpAssets";
import { useAuth } from "../context/AuthContext";

const WORKFLOW_STEPS = [
  {
    step: "01",
    title: "Image Acquisition",
    desc: "Capture hatchery tray or observation tank imagery via standard cameras or laboratory microscopes.",
    icon: Scan,
  },
  {
    step: "02",
    title: "Small-Object Preprocessing",
    desc: "Apply aquaculture LAB-CLAHE contrast enhancement and overlapping spatial tiling for translucent larvae.",
    icon: Layers,
  },
  {
    step: "03",
    title: "Deep-Learning Detection",
    desc: "Run YOLOv12-DualAttn or RT-DETR-SwinDConv to localize densely clustered post-larvae.",
    icon: Cpu,
  },
  {
    step: "04",
    title: "Automated Counting",
    desc: "Merge tiled predictions via NMS, filter by confidence threshold, and generate exact counts.",
    icon: Activity,
  },
  {
    step: "05",
    title: "EigenCAM Explainability",
    desc: "Project principal spatial activations via SVD to verify model focus on true shrimp anatomy.",
    icon: Eye,
  },
  {
    step: "06",
    title: "Auditable Records",
    desc: "Persist annotated imagery, bounding-box coordinates, and analytical trends in your database.",
    icon: FileSearch,
  },
];

export const LandingPage: React.FC = () => {
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* 1. Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8 h-16">
          <Link to="/" aria-label="Jananetra AI Home">
            <JananetraLogo size={36} />
          </Link>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <a href="#problem-solution" className="hover:text-navy-900 transition">Challenge</a>
            <a href="#how-it-works" className="hover:text-navy-900 transition">How It Works</a>
            <a href="#explainability" className="hover:text-navy-900 transition">Explainability</a>
            <a href="#shrimp-library" className="hover:text-navy-900 transition">Imagery</a>
          </nav>

          <div className="flex items-center gap-3">
            {user ? (
              <Link
                to="/app"
                className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-semibold text-white hover:bg-navy-800 transition shadow-sm"
              >
                Open Workspace
                <ArrowRight className="w-4 h-4" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="hidden sm:inline-flex text-sm font-semibold text-slate-700 hover:text-navy-900 px-3 py-2 transition"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-navy-900 to-ocean-600 px-4 py-2 text-sm font-semibold text-white hover:from-navy-800 hover:to-ocean-500 transition shadow-sm"
                >
                  Explore Platform
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      {/* 2. Hero Section */}
      <section className="relative overflow-hidden bg-gradient-to-b from-navy-950 via-navy-900 to-ocean-600/95 text-white">
        <div
          aria-hidden="true"
          className="absolute inset-0 opacity-25"
          style={{
            backgroundImage:
              "radial-gradient(circle at 20% 20%, rgba(45,212,191,0.35), transparent 45%), radial-gradient(circle at 80% 70%, rgba(40,137,204,0.35), transparent 50%)",
          }}
        />
        <OceanParticleField density={52} />
        <ShrimpSwarmScene />
        <div className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-16 lg:py-24 grid lg:grid-cols-12 gap-12 items-center">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55 }}
            className="lg:col-span-6 space-y-6"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-aqua-400/30 bg-aqua-500/10 px-3.5 py-1 text-xs font-semibold tracking-wide text-aqua-300">
              <Waves className="w-3.5 h-3.5" />
              Jananetra AI • Precision Vision for Smarter Aquaculture
            </div>

            <h1 className="font-display text-4xl sm:text-5xl lg:text-[54px] font-extrabold tracking-tight leading-[1.08]">
              See More. Count Smarter.{" "}
              <span className="text-aqua-300">Grow Better.</span>
            </h1>

            <p className="text-base sm:text-lg text-slate-200 leading-relaxed max-w-xl">
              An intelligent computer vision platform designed to detect and count post-larval
              shrimp with deep-learning technology, supporting more efficient aquaculture analysis.
            </p>

            <div className="flex flex-wrap items-center gap-4 pt-2">
              <Link
                to={user ? "/app/detect" : "/register"}
                className="inline-flex items-center gap-2 rounded-xl bg-aqua-500 px-6 py-3.5 text-sm font-semibold text-navy-950 hover:bg-aqua-400 transition shadow-lg"
              >
                Explore Platform
                <ArrowRight className="w-4 h-4" />
              </Link>
              <a
                href="#how-it-works"
                className="inline-flex items-center gap-2 rounded-xl border border-white/25 bg-white/5 px-6 py-3.5 text-sm font-semibold text-white hover:bg-white/10 transition"
              >
                See How It Works
              </a>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.1 }}
            className="lg:col-span-6"
          >
            <AnimatedShrimpDemo />
          </motion.div>
        </div>
      </section>

      {/* 3. Product Introduction */}
      <section className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-20">
        <div className="grid lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-6 space-y-5">
            <span className="text-xs font-bold uppercase tracking-widest text-aqua-600">
              Scientific Aquaculture Intelligence
            </span>
            <h2 className="font-display text-3xl sm:text-4xl font-bold text-navy-900 tracking-tight">
              Built specifically for translucent, millimeter-scale post-larval shrimp.
            </h2>
            <p className="text-slate-600 leading-relaxed">
              Unlike generic object detectors trained on terrestrial scenes, Jananetra AI addresses
              the optical realities of shrimp hatcheries: semi-transparent carapaces, water
              caustics, dense clustering, and overlapping antennae.
            </p>
            <ul className="space-y-3 text-sm text-slate-700">
              {[
                "Dedicated small-object preprocessing with aquaculture CLAHE and overlapping tiling",
                "Dual-model workbench comparing YOLOv12-DualAttn and RT-DETR-SwinDConv",
                "Architecture-aligned EigenCAM activation attribution for researcher verification",
              ].map((item) => (
                <li key={item} className="flex items-start gap-2.5">
                  <CheckCircle2 className="w-4 h-4 text-aqua-600 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="lg:col-span-6 grid grid-cols-2 gap-4">
            <div className="rounded-2xl overflow-hidden border border-slate-200 shadow-scientific bg-white">
              <img
                src="/images/shrimp/shrimp-macro-1.jpg"
                alt="Translucent shrimp macro photography"
                className="w-full h-56 object-cover"
              />
              <div className="p-3.5 text-xs text-slate-600">
                <span className="font-semibold text-navy-900 block">Translucent Morphology</span>
                Caridean specimen illustrating low-contrast water boundary detection.
              </div>
            </div>
            <div className="rounded-2xl overflow-hidden border border-slate-200 shadow-scientific bg-white mt-6">
              <img
                src="/images/shrimp/shrimp-palaemon-elegans-6.jpg"
                alt="Live shrimp over textured substrate"
                className="w-full h-56 object-cover"
              />
              <div className="p-3.5 text-xs text-slate-600">
                <span className="font-semibold text-navy-900 block">Substrate Separation</span>
                Distinguishing transparent larvae from tank or seabed backgrounds.
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 4. Problem Statement & 5. Solution */}
      <section id="problem-solution" className="bg-white border-y border-slate-200/80 py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-2xl mb-12">
            <span className="text-xs font-bold uppercase tracking-widest text-ocean-600">
              Why Automation Matters
            </span>
            <h2 className="font-display text-3xl font-bold text-navy-900 mt-2">
              Replacing fatiguing manual scoops with verifiable optical precision.
            </h2>
          </div>

          <div className="grid md:grid-cols-2 gap-8">
            <div className="rounded-2xl border border-slate-200 bg-slate-50/70 p-8 space-y-4">
              <div className="inline-flex items-center gap-2 rounded-lg bg-rose-50 px-3 py-1 text-xs font-semibold text-rose-700 border border-rose-200">
                The Hatchery Bottleneck
              </div>
              <h3 className="font-display text-xl font-bold text-navy-900">
                Manual Post-Larval Counting Challenges
              </h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Hatcheries routinely rely on visual estimation or manual bowl-by-bowl counting
                under time pressure before packing and transport.
              </p>
              <ul className="space-y-2.5 text-sm text-slate-700 pt-2">
                <li>• High operator eye fatigue during dense PL10–PL15 inspections</li>
                <li>• Subjective volumetric extrapolation causing stocking discrepancies</li>
                <li>• Prolonged handling outside oxygenated tanks increasing larval stress</li>
                <li>• Zero visual audit trail for buyer-hatchery quality verification</li>
              </ul>
            </div>

            <div className="rounded-2xl border border-aqua-500/30 bg-gradient-to-br from-aqua-50/70 to-white p-8 space-y-4 shadow-scientific">
              <div className="inline-flex items-center gap-2 rounded-lg bg-aqua-100 px-3 py-1 text-xs font-semibold text-aqua-600 border border-aqua-300/60">
                The Jananetra AI Approach
              </div>
              <h3 className="font-display text-xl font-bold text-navy-900">
                End-to-End Computer Vision Verification
              </h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Jananetra AI transforms a single tray photograph into localized bounding boxes,
                confidence diagnostics, and persistent hatchery batch records.
              </p>
              <ul className="space-y-2.5 text-sm text-slate-700 pt-2">
                <li>• Sub-second tiled inference preserving millimeter-scale shrimp features</li>
                <li>• Adjustable confidence & IoU controls tailored to tank density</li>
                <li>• Transparent model comparison & EigenCAM visual inspection</li>
                <li>• Downloadable annotated images & historical trend analytics</li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      {/* 6. How It Works & 7. Signature Rotating Shrimp Loader Preview */}
      <section id="how-it-works" className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-20">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-12">
          <div className="max-w-2xl">
            <span className="text-xs font-bold uppercase tracking-widest text-aqua-600">
              Pipeline Architecture
            </span>
            <h2 className="font-display text-3xl font-bold text-navy-900 mt-2">
              How Jananetra AI processes every sample
            </h2>
          </div>
          <Link
            to="/app/detect"
            className="inline-flex items-center gap-2 text-sm font-semibold text-ocean-600 hover:text-navy-900 transition"
          >
            Try Detection Workspace
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {WORKFLOW_STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <div
                key={item.step}
                className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm hover:shadow-scientific transition"
              >
                <div className="flex items-center justify-between mb-4">
                  <div className="w-10 h-10 rounded-xl bg-navy-900 text-aqua-300 flex items-center justify-center">
                    <Icon className="w-5 h-5" />
                  </div>
                  <span className="font-mono text-xs font-semibold text-slate-400">
                    STAGE {item.step}
                  </span>
                </div>
                <h3 className="font-display text-lg font-bold text-navy-900">{item.title}</h3>
                <p className="text-sm text-slate-600 mt-2 leading-relaxed">{item.desc}</p>
              </div>
            );
          })}
        </div>

        {/* Signature Loader showcase */}
        <div className="mt-12 rounded-2xl border border-slate-200 bg-white p-8 grid lg:grid-cols-12 gap-8 items-center shadow-scientific">
          <div className="lg:col-span-5 flex justify-center bg-slate-50 rounded-xl border border-slate-100 py-4">
            <ShrimpLoader
              mode="inline"
              size="md"
              message="Analyzing shrimp images..."
              subMessage="Signature Jananetra AI orbital prawn indicator active during model loading & inference"
            />
          </div>
          <div className="lg:col-span-7 space-y-3">
            <span className="text-xs font-bold uppercase tracking-widest text-aqua-600">
              Domain-Native UX
            </span>
            <h3 className="font-display text-2xl font-bold text-navy-900">
              Real-Time Processing Feedback Without Fabricated Progress
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Every asynchronous upload, model initialization, detection pass, comparison benchmark,
              and EigenCAM computation communicates exact pipeline state through our signature
              rotating prawn loader — without artificial progress percentages.
            </p>
          </div>
        </div>
      </section>

      {/* 10. Explainability & 11. Aquaculture Applications */}
      <section id="explainability" className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-20 space-y-20">
        <div className="grid lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-5">
            <div className="rounded-2xl overflow-hidden border border-slate-200 bg-navy-950 shadow-elevated">
              <img
                src="/images/shrimp/shrimp-larva-2.jpg"
                alt="Microscopic crustacean larva for explainability analysis"
                className="w-full h-72 object-contain bg-black"
              />
              <div className="p-4 bg-white border-t border-slate-200 text-xs text-slate-600">
                <span className="font-semibold text-navy-900 block">Microscopic Larval Structures</span>
                EigenCAM verifies that spatial activations focus on carapace, eye stalks, and
                body segments rather than tray artifacts.
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 space-y-5">
            <span className="text-xs font-bold uppercase tracking-widest text-aqua-600">
              Visual Explainability — EigenCAM
            </span>
            <h2 className="font-display text-3xl font-bold text-navy-900">
              Inspect why the network detects each shrimp.
            </h2>
            <p className="text-slate-600 leading-relaxed">
              Jananetra AI computes genuine Singular Value Decomposition (SVD) projections over
              architecture-specific convolutional feature maps (<code>neck.p3_out</code> and{" "}
              <code>encoder.ccff_p3</code>), producing side-by-side heatmaps and overlays without
              requiring backward gradients.
            </p>
            <div className="grid sm:grid-cols-2 gap-4 pt-2">
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <Microscope className="w-5 h-5 text-ocean-600 mb-2" />
                <h4 className="font-semibold text-sm text-navy-900">Artifact Rejection</h4>
                <p className="text-xs text-slate-600 mt-1">
                  Distinguish true larval detections from air bubbles, detritus, and water reflections.
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <ShieldCheck className="w-5 h-5 text-aqua-600 mb-2" />
                <h4 className="font-semibold text-sm text-navy-900">Scientific Accountability</h4>
                <p className="text-xs text-slate-600 mt-1">
                  Export original, heatmap, and blended overlays for peer review and QA audits.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Aquaculture Applications */}
        <div>
          <div className="max-w-2xl mb-10">
            <span className="text-xs font-bold uppercase tracking-widest text-ocean-600">
              Industry & Research Applications
            </span>
            <h2 className="font-display text-3xl font-bold text-navy-900 mt-2">
              Designed for commercial hatcheries and marine laboratories
            </h2>
          </div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-5">
            {[
              {
                title: "Shrimp Hatcheries",
                desc: "Standardize PL packing counts and reduce customer-hatchery quantity disputes.",
                icon: Waves,
              },
              {
                title: "Nursery & Pond Stocking",
                desc: "Verify stocking densities accurately to calibrate aeration and feed schedules.",
                icon: BarChart3,
              },
              {
                title: "Research Institutions",
                desc: "Compare attention CNNs vs transformers with reproducible mAP and EigenCAM logs.",
                icon: FlaskConical,
              },
              {
                title: "Connected Camera Stations",
                desc: "REST API integration ready for fixed overhead hatchery counting rigs.",
                icon: Sparkles,
              },
            ].map((app) => {
              const Icon = app.icon;
              return (
                <div key={app.title} className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                  <Icon className="w-6 h-6 text-aqua-600 mb-3" />
                  <h3 className="font-display font-bold text-navy-900">{app.title}</h3>
                  <p className="text-xs text-slate-600 mt-2 leading-relaxed">{app.desc}</p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 12. Shrimp Image Library & Future Scope */}
      <section id="shrimp-library" className="bg-white border-t border-slate-200 py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-10">
            <div>
              <span className="text-xs font-bold uppercase tracking-widest text-aqua-600">
                Curated Scientific Asset Library
              </span>
              <h2 className="font-display text-3xl font-bold text-navy-900 mt-2">
                Aquaculture & Post-Larval Reference Imagery
              </h2>
            </div>
            <p className="text-xs text-slate-500 max-w-md">
              Licensed scientific photographs from Wikimedia Commons illustrating real species,
              translucent morphologies, and aquaculture environments.
            </p>
          </div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-5">
            {SHRIMP_IMAGE_LIBRARY.slice(0, 4).map((asset) => (
              <div
                key={asset.id}
                className="rounded-2xl border border-slate-200 overflow-hidden bg-slate-50 flex flex-col"
              >
                <img
                  src={asset.src}
                  alt={asset.title}
                  className="w-full h-44 object-cover"
                  loading="lazy"
                />
                <div className="p-4 flex-1 flex flex-col justify-between">
                  <div>
                    <span className="text-[10px] font-mono uppercase tracking-wider text-ocean-600 font-semibold">
                      {asset.species}
                    </span>
                    <h3 className="font-semibold text-sm text-navy-900 mt-1">{asset.title}</h3>
                    <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{asset.caption}</p>
                  </div>
                  <span className="text-[10px] text-slate-400 mt-3">{asset.license}</span>
                </div>
              </div>
            ))}
          </div>

          {/* Future Scope banner */}
          <div className="mt-14 rounded-2xl border border-slate-200 bg-slate-50 p-8 grid md:grid-cols-3 gap-6">
            <div>
              <span className="text-xs font-bold uppercase tracking-widest text-ocean-600">
                Future Scope
              </span>
              <h3 className="font-display text-xl font-bold text-navy-900 mt-1">
                Platform Roadmap Beyond Counting
              </h3>
            </div>
            <div className="text-sm text-slate-600">
              <strong className="text-navy-900 block mb-1">Morphometric Sizing & Stage Grading</strong>
              Automated body-length distribution across PL5–PL20 stages from calibrated tray pixels.
            </div>
            <div className="text-sm text-slate-600">
              <strong className="text-navy-900 block mb-1">Edge & Multi-Site Hatchery Sync</strong>
              Offline-capable edge inference nodes feeding centralized PostgreSQL batch analytics.
            </div>
          </div>
        </div>
      </section>

      {/* 13. Call to Action */}
      <section className="bg-gradient-to-r from-navy-950 via-navy-900 to-ocean-600 text-white py-16">
        <div className="mx-auto max-w-5xl px-4 sm:px-6 text-center space-y-6">
          <h2 className="font-display text-3xl sm:text-4xl font-bold">
            Ready to evaluate Jananetra AI on your aquaculture imagery?
          </h2>
          <p className="text-slate-200 max-w-2xl mx-auto text-sm sm:text-base">
            Create an account to upload shrimp images, inspect detections, and analyze automated
            post-larval shrimp counts in real time.
          </p>
          <div className="flex flex-wrap justify-center gap-4 pt-2">
            <Link
              to={user ? "/app" : "/register"}
              className="inline-flex items-center gap-2 rounded-xl bg-aqua-500 px-6 py-3.5 text-sm font-semibold text-navy-950 hover:bg-aqua-400 transition"
            >
              Launch Jananetra AI
              <ArrowRight className="w-4 h-4" />
            </Link>
          </div>
        </div>
      </section>

      {/* 14. Footer */}
      <footer className="bg-navy-950 text-slate-400 border-t border-white/10 py-10">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row items-center justify-between gap-6">
          <JananetraLogo size={32} lightText showTagline />
          <div className="flex flex-wrap items-center gap-6 text-xs">
            <Link to="/login" className="hover:text-white transition">Sign In</Link>
            <Link to="/register" className="hover:text-white transition">Register</Link>
            <a href="http://localhost:8000/docs" target="_blank" rel="noreferrer" className="hover:text-white transition">
              API Swagger
            </a>
          </div>
          <p className="text-xs text-slate-500">
            © {new Date().getFullYear()} Jananetra AI. Scientific Computer Vision for Aquaculture.
          </p>
        </div>
      </footer>
    </div>
  );
};
