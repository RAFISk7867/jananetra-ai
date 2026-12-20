import React, { useEffect, useState } from "react";
import { CheckCircle2, KeyRound, Settings as SettingsIcon, Shield, Trash2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { apiRequest, ApiError } from "../lib/api";

interface SessionItem {
  id: string;
  user_agent: string | null;
  ip_address: string | null;
  is_revoked: boolean;
  expires_at: string;
  created_at: string;
  is_current: boolean;
}

export const SettingsPage: React.FC = () => {
  const { user, setUser } = useAuth();

  const [fullName, setFullName] = useState(user?.full_name || "");
  const [organization, setOrganization] = useState(user?.organization || "");
  const [themePref, setThemePref] = useState<"light" | "dark" | "system">(
    user?.theme_preference || "light"
  );
  const [defaultModel, setDefaultModel] = useState<"yolov12_dualattn" | "rtdetr_swindconv">(
    user?.default_model || "yolov12_dualattn"
  );
  const [defaultConf, setDefaultConf] = useState<number>(user?.default_confidence || 0.35);
  const [profileMsg, setProfileMsg] = useState<string | null>(null);
  const [profileErr, setProfileErr] = useState<string | null>(null);

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [pwMsg, setPwMsg] = useState<string | null>(null);
  const [pwErr, setPwErr] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionItem[]>([]);

  useEffect(() => {
    apiRequest<SessionItem[]>("/api/auth/sessions")
      .then(setSessions)
      .catch(() => {});
  }, []);

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setProfileMsg(null);
    setProfileErr(null);
    try {
      const updated = await apiRequest<any>("/api/auth/settings", {
        method: "PATCH",
        body: JSON.stringify({
          full_name: fullName,
          organization,
          theme_preference: themePref,
          default_model: defaultModel,
          default_confidence: defaultConf,
        }),
      });
      setUser(updated);
      setProfileMsg("Workspace settings saved.");
    } catch (err) {
      setProfileErr(err instanceof ApiError ? err.message : "Failed to save settings.");
    }
  };

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwMsg(null);
    setPwErr(null);
    if (newPassword.length < 8) {
      setPwErr("New password must be at least 8 characters.");
      return;
    }
    try {
      const res = await apiRequest<{ message: string }>("/api/auth/change-password", {
        method: "POST",
        body: JSON.stringify({
          current_password: currentPassword,
          new_password: newPassword,
        }),
      });
      setPwMsg(res.message);
      setCurrentPassword("");
      setNewPassword("");
    } catch (err) {
      setPwErr(err instanceof ApiError ? err.message : "Failed to change password.");
    }
  };

  const handleRevokeSession = async (id: string) => {
    await apiRequest(`/api/auth/sessions/${id}`, { method: "DELETE" });
    setSessions((prev) =>
      prev.map((s) => (s.id === id ? { ...s, is_revoked: true } : s))
    );
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="font-display text-2xl font-bold text-navy-900 dark:text-white flex items-center gap-2">
          <SettingsIcon className="w-6 h-6 text-aqua-500" />
          Workspace &amp; Account Settings
        </h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Manage your profile, theme, inference defaults, password, and active sessions.
        </p>
      </div>

      {/* Profile & Preferences */}
      <form
        onSubmit={handleSaveProfile}
        className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 space-y-4 shadow-sm"
      >
        <h2 className="font-display font-bold text-base text-navy-900 dark:text-white">
          Profile &amp; Application Preferences
        </h2>

        {profileMsg && (
          <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-800">
            <CheckCircle2 className="w-4 h-4" />
            {profileMsg}
          </div>
        )}
        {profileErr && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            {profileErr}
          </div>
        )}

        <div className="grid sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-semibold mb-1">Full Name</label>
            <input
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">Organization</label>
            <input
              type="text"
              value={organization}
              onChange={(e) => setOrganization(e.target.value)}
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">Account Email</label>
            <input
              type="email"
              disabled
              value={user?.email || ""}
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-slate-100 dark:bg-navy-800 px-3 py-2 text-sm text-slate-500"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">Theme Preference</label>
            <select
              value={themePref}
              onChange={(e) => setThemePref(e.target.value as any)}
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
            >
              <option value="light">Light (Scientific Day)</option>
              <option value="dark">Dark (Deep Navy Lab)</option>
              <option value="system">Match System</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">Default Detection Model</label>
            <select
              value={defaultModel}
              onChange={(e) => setDefaultModel(e.target.value as any)}
              className="w-full rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
            >
              <option value="yolov12_dualattn">YOLOv12-DualAttn</option>
              <option value="rtdetr_swindconv">RT-DETR-SwinDConv</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold mb-1">
              Default Confidence Threshold ({defaultConf.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={defaultConf}
              onChange={(e) => setDefaultConf(parseFloat(e.target.value))}
              className="w-full accent-teal-600 mt-2"
            />
          </div>
        </div>

        <button
          type="submit"
          className="rounded-xl bg-navy-900 dark:bg-aqua-500 px-5 py-2.5 text-xs font-semibold text-white dark:text-navy-950 hover:bg-navy-800 transition"
        >
          Save Preferences
        </button>
      </form>

      {/* Password Change */}
      <form
        onSubmit={handlePasswordChange}
        className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 space-y-4 shadow-sm"
      >
        <h2 className="font-display font-bold text-base text-navy-900 dark:text-white flex items-center gap-2">
          <KeyRound className="w-4 h-4 text-aqua-500" />
          Change Password
        </h2>
        {pwMsg && (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-800">
            {pwMsg}
          </div>
        )}
        {pwErr && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            {pwErr}
          </div>
        )}
        <div className="grid sm:grid-cols-2 gap-4">
          <input
            type="password"
            required
            placeholder="Current password"
            value={currentPassword}
            onChange={(e) => setCurrentPassword(e.target.value)}
            className="rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
          />
          <input
            type="password"
            required
            placeholder="New password (min 8 chars)"
            value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)}
            className="rounded-xl border border-slate-200 dark:border-navy-700 bg-white dark:bg-navy-950 px-3 py-2 text-sm"
          />
        </div>
        <button
          type="submit"
          className="rounded-xl border border-slate-300 dark:border-navy-700 px-4 py-2 text-xs font-semibold hover:bg-slate-50 dark:hover:bg-navy-800 transition"
        >
          Update Password
        </button>
      </form>

      {/* Session Management */}
      <div className="rounded-2xl border border-slate-200 dark:border-navy-800 bg-white dark:bg-navy-900 p-6 space-y-4 shadow-sm">
        <h2 className="font-display font-bold text-base text-navy-900 dark:text-white flex items-center gap-2">
          <Shield className="w-4 h-4 text-aqua-500" />
          Active &amp; Recent Sessions
        </h2>
        <div className="divide-y divide-slate-100 dark:divide-navy-800 text-xs">
          {sessions.map((s) => (
            <div key={s.id} className="py-3 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="font-medium truncate">
                  {s.user_agent || "Browser Session"}{" "}
                  {s.is_current && (
                    <span className="ml-1.5 rounded bg-aqua-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-aqua-600 dark:text-aqua-300">
                      Current
                    </span>
                  )}
                </div>
                <div className="text-slate-400 font-mono text-[11px]">
                  IP: {s.ip_address || "local"} • Created {new Date(s.created_at).toLocaleString()}
                </div>
              </div>
              {s.is_revoked ? (
                <span className="text-[11px] text-slate-400">Revoked</span>
              ) : (
                <button
                  type="button"
                  onClick={() => handleRevokeSession(s.id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-navy-700 px-2.5 py-1 text-[11px] text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-950/30"
                >
                  <Trash2 className="w-3 h-3" /> Revoke
                </button>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
