import React, { useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import {
  BarChart3,
  Eye,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  ScanSearch,
  Settings,
  Sparkles,
  X,
} from "lucide-react";
import { JananetraLogo } from "./JananetraLogo";
import { ShrimpLoader } from "./ShrimpLoader";
import { useAuth } from "../context/AuthContext";

const NAV_ITEMS = [
  { to: "/app", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/app/detect", label: "Shrimp Detection", icon: ScanSearch },
  { to: "/app/explainability", label: "Explainability", icon: Eye },
  { to: "/app/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/app/history", label: "Detection History", icon: History },
  { to: "/app/settings", label: "Settings", icon: Settings },
];

export const WorkspaceLayout: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);

  const handleLogout = async () => {
    setSigningOut(true);
    await logout();
    navigate("/login", { replace: true });
  };

  const renderNavLinks = () => (
    <nav className="space-y-1 px-3 py-4">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        return (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            onClick={() => setSidebarOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                isActive
                  ? "bg-aqua-500/15 text-aqua-300 border border-aqua-400/25"
                  : "text-slate-300 hover:bg-white/5 hover:text-white border border-transparent"
              }`
            }
          >
            <Icon className="w-4 h-4 shrink-0" />
            <span>{item.label}</span>
          </NavLink>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-navy-950 text-slate-900 dark:text-slate-100">
      {signingOut && <ShrimpLoader mode="fullscreen" size="lg" message="Signing out securely..." />}

      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-navy-950 border-r border-navy-800 text-white">
        <div className="flex h-16 items-center px-5 border-b border-white/10">
          <Link to="/">
            <JananetraLogo size={32} lightText />
          </Link>
        </div>

        <div className="flex-1 overflow-y-auto">{renderNavLinks()}</div>

        <div className="p-4 border-t border-white/10 space-y-3">
          <Link
            to="/pitch-deck"
            className="flex items-center gap-2.5 rounded-xl border border-white/15 bg-white/5 px-3.5 py-2 text-xs font-medium text-aqua-300 hover:bg-white/10 transition"
          >
            <Sparkles className="w-4 h-4" />
            <span>Our Solution</span>
          </Link>

          <div className="flex items-center justify-between gap-2 pt-1">
            <div className="min-w-0">
              <div className="truncate text-xs font-semibold text-white">{user?.full_name}</div>
              <div className="truncate text-[11px] text-slate-400">{user?.email}</div>
            </div>
            <button
              type="button"
              onClick={handleLogout}
              title="Sign out"
              className="p-2 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-white/5 transition"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* Mobile drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-navy-950/70 backdrop-blur-xs"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 w-64 bg-navy-950 text-white flex flex-col justify-between h-full">
            <div>
              <div className="flex h-16 items-center justify-between px-4 border-b border-white/10">
                <JananetraLogo size={30} lightText />
                <button
                  type="button"
                  aria-label="Close navigation"
                  onClick={() => setSidebarOpen(false)}
                  className="p-1.5 rounded-lg text-slate-400 hover:text-white"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
              {renderNavLinks()}
            </div>
            <div className="p-4 border-t border-white/10">
              <button
                type="button"
                onClick={handleLogout}
                className="w-full flex items-center justify-center gap-2 rounded-xl border border-white/15 py-2 text-xs font-semibold text-rose-300 hover:bg-white/5"
              >
                <LogOut className="w-4 h-4" />
                Sign Out
              </button>
            </div>
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 h-16 border-b border-slate-200 dark:border-navy-800 bg-white/90 dark:bg-navy-900/90 backdrop-blur-md px-4 sm:px-6 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-800"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-xs font-medium text-slate-500 dark:text-slate-400 hidden sm:block">
              Jananetra AI Aquaculture Vision Workbench
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden sm:inline-flex items-center rounded-full bg-aqua-500/10 border border-aqua-500/25 px-3 py-1 text-xs font-medium text-aqua-600 dark:text-aqua-300">
              {user?.role.replace("_", " ")}
            </span>
            <Link
              to="/app/detect"
              className="rounded-lg bg-navy-900 dark:bg-aqua-500 px-3.5 py-1.5 text-xs font-semibold text-white dark:text-navy-950 hover:bg-navy-800 dark:hover:bg-aqua-400 transition"
            >
              New Detection
            </Link>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          <AnimatePresence mode="wait">
            <motion.div
              key={location.pathname}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22, ease: "easeOut" }}
            >
              <Outlet />
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
};
