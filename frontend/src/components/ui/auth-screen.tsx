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

  const clerkAppearance = {
    layout: {
      socialButtonsPlacement: "top" as const,
      showOptionalFields: false,
    },
    variables: {
      colorBackground: "rgba(18, 18, 18, 0.65)",
      colorText: "white",
      colorInputText: "white",
      colorInputBackground: "rgba(255, 255, 255, 0.04)",
      colorTextSecondary: "rgba(255,255,255,0.4)",
      colorDanger: "#ff3333",
    },
    elements: {
      card: {
        backdropFilter: "blur(40px) saturate(150%)",
        border: "1px solid rgba(255, 255, 255, 0.08)",
        boxShadow: "0 30px 60px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1)",
      }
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

      {/* Left Pane: Interactive Background */}
      <div className="auth-pane-3d">
        <RobotCanvasBackground color="#888" metalness={0.2} pantallaBrillo={1.5} />
        <div className="auth-bg-overlay" />
      </div>

      {/* Right Pane: Auth Card (Clerk) */}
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
