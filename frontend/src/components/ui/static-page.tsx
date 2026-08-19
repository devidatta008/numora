import React from "react";
import { ArrowLeft } from "lucide-react";

interface StaticPageProps {
  pageId: string;
  onBack: () => void;
}

export function StaticPage({ pageId, onBack }: StaticPageProps) {
  const contentMap: Record<string, { title: string; content: React.ReactNode }> = {
    docs: {
      title: "Documentation",
      content: (
        <>
          <p>Welcome to the Numora Documentation.</p>
          <h3>Getting Started</h3>
          <p>Numora is an interactive physics and math simulation engine. You can enter natural language queries like "projectile motion at 60 degrees" and our AI will dynamically generate a 3D or 2D simulation.</p>
          <h3>API Reference</h3>
          <p>Our REST API and WebSocket interfaces are currently in private beta. If you'd like early access to build on top of the Numora engine, please contact us.</p>
        </>
      )
    },
    about: {
      title: "About Us",
      content: (
        <>
          <p>We are a team of physicists, engineers, and designers who believe that learning and exploring the universe should be a beautiful, interactive experience.</p>
          <p>Numora was built to bridge the gap between abstract mathematical concepts and tangible visual intuition.</p>
        </>
      )
    },
    github: {
      title: "Open Source",
      content: (
        <>
          <p>We believe in the power of open source to accelerate scientific discovery and education.</p>
          <p>The core rendering engine of Numora will be open-sourced soon. Stay tuned on our GitHub repository for updates and contribution guidelines.</p>
        </>
      )
    },
    contact: {
      title: "Contact",
      content: (
        <>
          <p>Have questions, feedback, or want to partner with us?</p>
          <p>Email us at: <strong style={{ color: 'var(--teal)' }}>hello@numora.co.in</strong></p>
          <p>We typically respond within 24 hours.</p>
        </>
      )
    },
    privacy: {
      title: "Privacy Policy",
      content: (
        <>
          <p>Your privacy is important to us. Numora collects minimal usage data to improve our AI models and simulation accuracy.</p>
          <p>We do not sell your personal data to third parties. All authentication is securely handled via Clerk.</p>
        </>
      )
    },
    terms: {
      title: "Terms of Service",
      content: (
        <>
          <p>By using Numora, you agree to not misuse our simulation engine for malicious purposes.</p>
          <p>The simulations provided are for educational and visualization purposes and should not be used for critical engineering decisions without independent verification.</p>
        </>
      )
    },
    support: {
      title: "Support",
      content: (
        <>
          <p>Need help with your account or experiencing a bug in a simulation?</p>
          <p>Please reach out to our support team at <strong style={{ color: 'var(--teal)' }}>support@numora.co.in</strong>.</p>
        </>
      )
    }
  };

  const page = contentMap[pageId] || { title: "Not Found", content: <p>The page you are looking for does not exist.</p> };

  return (
    <div className="static-page-wrapper">
      <div className="static-page-header">
        <button className="static-page-back" onClick={onBack}>
          <ArrowLeft size={16} />
          <span>Back</span>
        </button>
        <div className="static-page-brand">
          <span className="napp-logo-mark">◉</span>
          <span>Numora</span>
        </div>
      </div>

      <div className="static-page-content">
        <div className="static-page-card">
          <h1 className="static-page-title">{page.title}</h1>
          <div className="static-page-prose">
            {page.content}
          </div>
        </div>
      </div>
    </div>
  );
}
