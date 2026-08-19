import { SignIn, SignUp } from "@clerk/clerk-react";
import { useState, useEffect } from "react";
import { RobotCanvasBackground, CustomCursor } from "./robot-hero";

interface AuthScreenProps {
  onSuccess?: () => void;
  onBack: () => void;
}

export function AuthScreen({ onBack }: AuthScreenProps) {
  const [hash, setHash] = useState(window.location.hash);

  useEffect(() => {
    const onHashChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const isSignUp = hash.includes("sign-up");

  // Liquid Glass Clerk appearance — dark cosmos glass card
  const clerkAppearance = {
    layout: {
      socialButtonsPlacement: "top" as const,
      showOptionalFields: false,
    },
    variables: {
      colorBackground: "rgba(10, 12, 22, 0.72)",
      colorText: "rgba(255,255,255,0.95)",
      colorInputText: "rgba(255,255,255,0.95)",
      colorInputBackground: "rgba(255, 255, 255, 0.06)",
      colorTextSecondary: "rgba(255,255,255,0.50)",
      colorDanger: "#fb7185",
      colorPrimary: "#a78bfa",
      borderRadius: "16px",
      fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
    },
    elements: {
      card: {
        backdropFilter: "blur(48px) saturate(200%) brightness(1.08)",
        WebkitBackdropFilter: "blur(48px) saturate(200%) brightness(1.08)",
        border: "1px solid rgba(255, 255, 255, 0.12)",
        boxShadow: [
          "inset 0 1.5px 0 rgba(255,255,255,0.18)",
          "inset 1px 0 0 rgba(255,255,255,0.06)",
          "0 24px 64px rgba(0, 0, 0, 0.70)",
          "0 0 0 1px rgba(0,0,0,0.20)",
          "0 0 40px rgba(167, 139, 250, 0.12)",
        ].join(', '),
        background: "rgba(10, 12, 22, 0.72)",
      },
      headerTitle: {
        color: "rgba(255,255,255,0.95)",
        fontWeight: "800",
        letterSpacing: "-0.5px",
      },
      headerSubtitle: {
        color: "rgba(255,255,255,0.50)",
      },
      formFieldInput: {
        background: "rgba(255, 255, 255, 0.06)",
        border: "1px solid rgba(255,255,255,0.12)",
        color: "rgba(255,255,255,0.95)",
        borderRadius: "10px",
        boxShadow: "inset 0 1px 0 rgba(255,255,255,0.05)",
      },
      formButtonPrimary: {
        background: "linear-gradient(135deg, #a78bfa 0%, #38bdf8 40%, #34d399 70%, #fb7185 100%)",
        border: "none",
        boxShadow: "0 4px 20px rgba(167,139,250,0.40)",
        fontWeight: "700",
        textShadow: "0 1px 3px rgba(0,0,0,0.25)",
        borderRadius: "999px",
      },
      socialButtonsBlockButton: {
        background: "rgba(255,255,255,0.06)",
        border: "1px solid rgba(255,255,255,0.10)",
        color: "rgba(255,255,255,0.85)",
        borderRadius: "10px",
        boxShadow: "inset 0 1px 0 rgba(255,255,255,0.05)",
      },
      dividerLine: {
        background: "rgba(255,255,255,0.08)",
      },
      dividerText: {
        color: "rgba(255,255,255,0.30)",
      },
      footerActionLink: {
        color: "#a78bfa",
      },
      identityPreviewText: {
        color: "rgba(255,255,255,0.85)",
      },
      identityPreviewEditButton: {
        color: "#a78bfa",
      },
    }
  };

  return (
    <div className="auth-layout-grid">
      <CustomCursor />
      
      <div className="auth-header-bar">
        <button className="auth-back-btn" onClick={onBack}>
          ← Back
        </button>
      </div>

      {/* Left Pane: Interactive 3D Robot */}
      <div className="auth-pane-3d">
        <RobotCanvasBackground color="#888" metalness={0.2} pantallaBrillo={1.5} />
        <div className="auth-bg-overlay" />
      </div>

      {/* Right Pane: Clerk Auth Card */}
      <div className="auth-pane-form">
        <div className="auth-card">
          <div className="auth-clerk-wrapper">
            {isSignUp ? (
              <SignUp routing="hash" appearance={clerkAppearance} signInUrl="/#" />
            ) : (
              <SignIn routing="hash" appearance={clerkAppearance} signUpUrl="/#/sign-up" />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
