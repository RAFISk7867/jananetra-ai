import React, { Suspense } from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { ShrimpLoader } from "./components/ShrimpLoader";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Suspense fallback={<ShrimpLoader mode="fullscreen" size="lg" message="Initializing Jananetra AI..." />}>
      <App />
    </Suspense>
  </React.StrictMode>
);
