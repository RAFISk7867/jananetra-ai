import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { MotionConfig } from "framer-motion";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ShrimpLoader } from "./components/ShrimpLoader";
import { WorkspaceLayout } from "./components/WorkspaceLayout";
import { LandingPage } from "./pages/LandingPage";
import { AuthPage } from "./pages/AuthPage";
import { OverviewPage } from "./pages/OverviewPage";
import { DetectionPage } from "./pages/DetectionPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { HistoryPage } from "./pages/HistoryPage";
import { SettingsPage } from "./pages/SettingsPage";
import { PitchDeckPage } from "./pages/PitchDeckPage";

const ProtectedRoute: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, initializing } = useAuth();
  if (initializing) {
    return <ShrimpLoader mode="fullscreen" size="lg" message="Initializing Jananetra AI..." />;
  }
  if (!user) {
    return <Navigate to="/login" replace />;
  }
  return <>{children}</>;
};

const PublicOnlyRoute: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, initializing } = useAuth();
  if (initializing) {
    return <ShrimpLoader mode="fullscreen" size="lg" message="Initializing Jananetra AI..." />;
  }
  if (user) {
    return <Navigate to="/app" replace />;
  }
  return <>{children}</>;
};

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/pitch-deck" element={<PitchDeckPage />} />
            <Route
              path="/login"
              element={
                <PublicOnlyRoute>
                  <AuthPage mode="login" />
                </PublicOnlyRoute>
              }
            />
            <Route
              path="/register"
              element={
                <PublicOnlyRoute>
                  <AuthPage mode="register" />
                </PublicOnlyRoute>
              }
            />
            <Route path="/forgot-password" element={<AuthPage mode="forgot" />} />

            <Route
              path="/app"
              element={
                <ProtectedRoute>
                  <WorkspaceLayout />
                </ProtectedRoute>
              }
            >
              <Route index element={<OverviewPage />} />
              <Route path="detect" element={<DetectionPage />} />
              <Route path="compare" element={<Navigate to="/app" replace />} />
              <Route path="training" element={<Navigate to="/app" replace />} />
              <Route path="explainability" element={<ExplainabilityPage />} />
              <Route path="analytics" element={<AnalyticsPage />} />
              <Route path="history" element={<HistoryPage />} />
              <Route path="settings" element={<SettingsPage />} />
            </Route>

            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </MotionConfig>
  );
}

export default App;
