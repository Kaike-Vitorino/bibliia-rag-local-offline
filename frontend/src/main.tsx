import React from "react";
import ReactDOM from "react-dom/client";
import AuthGate from "./components/AuthGate";
import "./styles.css";
import "./styles/auth.css";
import "./styles/viewer-overrides.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <AuthGate />
  </React.StrictMode>
);
