import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiRequest, TOKEN_STORAGE_KEY } from "../lib/api";

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  organization: string | null;
  role: string;
  theme_preference: "light" | "dark" | "system";
  default_model: "yolov12_dualattn" | "rtdetr_swindconv";
  default_confidence: number;
  created_at: string;
}

interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_at: string;
  user: UserProfile;
}

interface AuthContextValue {
  user: UserProfile | null;
  initializing: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (payload: {
    email: string;
    full_name: string;
    organization?: string;
    role: string;
    password: string;
  }) => Promise<void>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
  setUser: React.Dispatch<React.SetStateAction<UserProfile | null>>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

function applyTheme(pref: string | undefined) {
  const root = document.documentElement;
  if (pref === "dark") {
    root.classList.add("dark");
  } else if (pref === "system") {
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.classList.toggle("dark", prefersDark);
  } else {
    root.classList.remove("dark");
  }
}

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [initializing, setInitializing] = useState(true);

  const refreshUser = useCallback(async () => {
    const token = localStorage.getItem(TOKEN_STORAGE_KEY);
    if (!token) {
      setUser(null);
      setInitializing(false);
      return;
    }
    try {
      const me = await apiRequest<UserProfile>("/api/auth/me");
      setUser(me);
      applyTheme(me.theme_preference);
    } catch {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
      setUser(null);
    } finally {
      setInitializing(false);
    }
  }, []);

  useEffect(() => {
    refreshUser();
  }, [refreshUser]);

  useEffect(() => {
    applyTheme(user?.theme_preference);
  }, [user?.theme_preference]);

  const login = async (email: string, password: string) => {
    const res = await apiRequest<AuthResponse>(
      "/api/auth/login",
      {
        method: "POST",
        body: JSON.stringify({ email, password }),
      },
      false
    );
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setUser(res.user);
    applyTheme(res.user.theme_preference);
  };

  const register = async (payload: {
    email: string;
    full_name: string;
    organization?: string;
    role: string;
    password: string;
  }) => {
    const res = await apiRequest<AuthResponse>(
      "/api/auth/register",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      false
    );
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setUser(res.user);
    applyTheme(res.user.theme_preference);
  };

  const logout = async () => {
    try {
      await apiRequest("/api/auth/logout", { method: "POST" });
    } catch {
      // Ignore expired/already revoked token on logout
    } finally {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
      setUser(null);
      applyTheme("light");
    }
  };

  return (
    <AuthContext.Provider value={{ user, initializing, login, register, logout, refreshUser, setUser }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
