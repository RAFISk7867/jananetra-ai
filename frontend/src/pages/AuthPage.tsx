import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowLeft, CheckCircle2, Eye, EyeOff, Lock, Mail, User as UserIcon, Building2 } from "lucide-react";
import { JananetraLogo } from "../components/JananetraLogo";
import { ShrimpLoader } from "../components/ShrimpLoader";
import { useAuth } from "../context/AuthContext";
import { apiRequest, ApiError } from "../lib/api";

type AuthMode = "login" | "register" | "forgot";

interface AuthPageProps {
  mode: AuthMode;
}

export const AuthPage: React.FC<AuthPageProps> = ({ mode }) => {
  const navigate = useNavigate();
  const { login, register } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [organization, setOrganization] = useState("");
  const [role, setRole] = useState("researcher");
  const [showPw, setShowPw] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [forgotSuccess, setForgotSuccess] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setForgotSuccess(null);

    if (!email.trim()) {
      setError("Please enter your email address.");
      return;
    }
    if (mode !== "forgot" && password.length < (mode === "register" ? 8 : 1)) {
      setError(
        mode === "register"
          ? "Password must be at least 8 characters long."
          : "Please enter your password."
      );
      return;
    }
    if (mode === "register" && fullName.trim().length < 2) {
      setError("Please enter your full name.");
      return;
    }

    setLoading(true);
    try {
      if (mode === "login") {
        await login(email.trim(), password);
        navigate("/app", { replace: true });
      } else if (mode === "register") {
        await register({
          email: email.trim(),
          full_name: fullName.trim(),
          organization: organization.trim() || undefined,
          role,
          password,
        });
        navigate("/app", { replace: true });
      } else {
        const res = await apiRequest<{ message: string }>(
          "/api/auth/forgot-password",
          { method: "POST", body: JSON.stringify({ email: email.trim() }) },
          false
        );
        setForgotSuccess(res.message);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Unable to reach Jananetra AI authentication service.");
      }
    } finally {
      setLoading(false);
    }
  };

  const loaderMessage =
    mode === "login"
      ? "Authenticating Jananetra AI session..."
      : mode === "register"
      ? "Provisioning your aquaculture workspace..."
      : "Processing recovery request...";

  return (
    <div className="min-h-screen grid lg:grid-cols-12 bg-slate-50">
      {/* Left scientific branding panel */}
      <div className="hidden lg:flex lg:col-span-5 relative bg-navy-950 text-white p-10 flex-col justify-between overflow-hidden">
        <img
          src="/images/shrimp/shrimp-macro-1.jpg"
          alt="Post-larval shrimp scientific backdrop"
          className="absolute inset-0 w-full h-full object-cover opacity-25"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-navy-950/90 via-navy-900/80 to-ocean-600/85" />

        <div className="relative z-10">
          <Link to="/">
            <JananetraLogo size={38} lightText showTagline />
          </Link>
        </div>

        <div className="relative z-10 space-y-5 max-w-md">
          <h1 className="font-display text-3xl font-bold leading-snug">
            Scientific Post-Larval Shrimp Detection & Counting
          </h1>
          <p className="text-sm text-slate-200 leading-relaxed">
            Access dual deep-learning inference (YOLOv12-DualAttn & RT-DETR-SwinDConv), EigenCAM
            spatial explainability, and auditable batch analytics.
          </p>
          <div className="rounded-xl border border-white/15 bg-navy-950/60 p-4 text-xs text-slate-300 space-y-1">
            <div className="font-semibold text-aqua-300">Scientific Integrity Guarantee</div>
            <p>
              All counts, bounding boxes, and evaluation metrics reflect actual model inference
              and verified database records.
            </p>
          </div>
        </div>

        <div className="relative z-10 text-xs text-slate-400">
          Precision Vision for Smarter Aquaculture
        </div>
      </div>

      {/* Right form panel */}
      <div className="lg:col-span-7 flex items-center justify-center p-6 sm:p-10 relative">
        {loading && <ShrimpLoader mode="overlay" size="md" message={loaderMessage} />}

        <div className="w-full max-w-md space-y-6 bg-white rounded-2xl border border-slate-200 p-7 sm:p-9 shadow-scientific">
          <div className="flex items-center justify-between">
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-navy-900 transition"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Home
            </Link>
            <div className="lg:hidden">
              <JananetraLogo size={28} />
            </div>
          </div>

          <div>
            <h2 className="font-display text-2xl font-bold text-navy-900">
              {mode === "login"
                ? "Sign in to Jananetra AI"
                : mode === "register"
                ? "Create your workspace account"
                : "Reset your password"}
            </h2>
            <p className="text-sm text-slate-500 mt-1">
              {mode === "login"
                ? "Enter your credentials to access the computer vision workspace."
                : mode === "register"
                ? "Register as an aquaculture researcher, engineer, or hatchery manager."
                : "Enter your account email to request password recovery."}
            </p>
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
              <span>{error}</span>
            </div>
          )}

          {forgotSuccess && (
            <div
              role="status"
              className="flex items-start gap-2.5 rounded-xl border border-aqua-300 bg-aqua-50 p-3.5 text-xs text-aqua-600"
            >
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{forgotSuccess}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === "register" && (
              <>
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                    Full Name
                  </label>
                  <div className="relative">
                    <UserIcon className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      required
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      placeholder="Dr. Ananya Rao"
                      className="w-full rounded-xl border border-slate-200 pl-9 pr-3 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-aqua-500/40 focus:border-aqua-500"
                    />
                  </div>
                </div>

                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Organization (Optional)
                    </label>
                    <div className="relative">
                      <Building2 className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={organization}
                        onChange={(e) => setOrganization(e.target.value)}
                        placeholder="Marine Hatchery Lab"
                        className="w-full rounded-xl border border-slate-200 pl-9 pr-3 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-aqua-500/40 focus:border-aqua-500"
                      />
                    </div>
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Role
                    </label>
                    <select
                      value={role}
                      onChange={(e) => setRole(e.target.value)}
                      className="w-full rounded-xl border border-slate-200 px-3 py-2.5 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-aqua-500/40 focus:border-aqua-500"
                    >
                      <option value="researcher">Researcher</option>
                      <option value="hatchery_manager">Hatchery Manager</option>
                      <option value="aquaculture_engineer">Aquaculture Engineer</option>
                    </select>
                  </div>
                </div>
              </>
            )}

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Email Address
              </label>
              <div className="relative">
                <Mail className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="researcher@aquaculture.org"
                  className="w-full rounded-xl border border-slate-200 pl-9 pr-3 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-aqua-500/40 focus:border-aqua-500"
                />
              </div>
            </div>

            {mode !== "forgot" && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="block text-xs font-semibold text-slate-700">Password</label>
                  {mode === "login" && (
                    <Link
                      to="/forgot-password"
                      className="text-xs font-medium text-ocean-600 hover:underline"
                    >
                      Forgot password?
                    </Link>
                  )}
                </div>
                <div className="relative">
                  <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type={showPw ? "text" : "password"}
                    required
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={mode === "register" ? "Minimum 8 characters" : "Enter password"}
                    className="w-full rounded-xl border border-slate-200 pl-9 pr-10 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-aqua-500/40 focus:border-aqua-500"
                  />
                  <button
                    type="button"
                    aria-label={showPw ? "Hide password" : "Show password"}
                    onClick={() => setShowPw((p) => !p)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
                  >
                    {showPw ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-navy-900 py-3 text-sm font-semibold text-white hover:bg-navy-800 disabled:opacity-60 transition shadow-sm"
            >
              {mode === "login"
                ? "Sign In"
                : mode === "register"
                ? "Create Account"
                : "Send Recovery Request"}
            </button>
          </form>

          <div className="pt-4 border-t border-slate-100 text-center text-xs text-slate-600">
            {mode === "login" ? (
              <>
                New to Jananetra AI?{" "}
                <Link to="/register" className="font-semibold text-ocean-600 hover:underline">
                  Create an account
                </Link>
              </>
            ) : (
              <>
                Already have an account?{" "}
                <Link to="/login" className="font-semibold text-ocean-600 hover:underline">
                  Sign in
                </Link>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
