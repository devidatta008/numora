import React, { useState, useEffect } from 'react';
import { getAdminConfig, updateAdminConfig } from '@/api';
import { useAuth } from '@clerk/clerk-react';

interface AdminPageProps {
  onBack: () => void;
}

export function AdminPage({ onBack }: AdminPageProps) {
  const { getToken } = useAuth();
  
  const [provider, setProvider] = useState('gemini');
  const [modelId, setModelId] = useState('gemini-1.5-flash');
  const [apiKey, setApiKey] = useState('');
  const [hasApiKey, setHasApiKey] = useState(false);
  
  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{type: 'error' | 'success', text: string} | null>(null);

  useEffect(() => {
    let cancelled = false;
    getToken().then((token) => {
      if (cancelled) return;
      getAdminConfig(token).then((config) => {
        if (cancelled) return;
        setProvider(config.provider);
        setModelId(config.model_id);
        setHasApiKey(config.has_api_key);
        setIsLoading(false);
      }).catch((err) => {
        if (cancelled) return;
        console.error(err);
        setStatusMsg({ type: 'error', text: 'Failed to load configuration' });
        setIsLoading(false);
      });
    });
    return () => { cancelled = true; };
  }, [getToken]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    setStatusMsg(null);
    try {
      const token = await getToken();
      await updateAdminConfig(provider, modelId, apiKey, token);
      setStatusMsg({ type: 'success', text: 'Configuration saved successfully.' });
      setHasApiKey(true);
      setApiKey('');
    } catch (err) {
      setStatusMsg({ type: 'error', text: (err as Error).message });
    }
    setIsSaving(false);
  };

  return (
    <div className="admin-page">
      <div className="admin-container">
        <button className="admin-back-btn" onClick={onBack}>
          ← Back to App
        </button>

        <h1 className="admin-title">AI Provider Settings</h1>
        <p className="admin-subtitle">
          Configure the backend AI engine. Numora supports any provider (OpenAI, Anthropic, Gemini, Groq, local models) via LiteLLM.
        </p>

        {isLoading ? (
          <div style={{ opacity: 0.5, color: 'var(--t-secondary)', fontSize: '14px' }}>
            Loading configuration...
          </div>
        ) : (
          <form className="admin-form" onSubmit={handleSave}>
            <div className="admin-field">
              <label className="admin-label">Provider</label>
              <select
                className="admin-select"
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
              >
                <option value="gemini">Google Gemini</option>
                <option value="openai">OpenAI</option>
                <option value="anthropic">Anthropic</option>
                <option value="groq">Groq</option>
                <option value="ollama">Local (Ollama)</option>
                <option value="custom">Custom LiteLLM Provider</option>
              </select>
            </div>

            <div className="admin-field">
              <label className="admin-label">Model ID</label>
              <input
                type="text"
                className="admin-input"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                placeholder="e.g. gemini-1.5-pro, gpt-4o, claude-3-5-sonnet-20240620"
              />
              <span className="admin-hint">Must match the model ID expected by LiteLLM for the selected provider.</span>
            </div>

            <div className="admin-field">
              <label className="admin-label">
                API Key{' '}
                {hasApiKey && !apiKey && (
                  <span style={{ color: 'var(--teal)', fontWeight: 400 }}>(Currently Set ✓)</span>
                )}
              </label>
              <input
                type="password"
                className="admin-input"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder={hasApiKey ? 'Leave blank to keep existing key' : 'Enter API key'}
              />
            </div>

            {statusMsg && (
              <div className={`admin-status ${statusMsg.type === 'success' ? 'admin-status-success' : 'admin-status-error'}`}>
                {statusMsg.text}
              </div>
            )}

            <button
              type="submit"
              className="admin-save-btn"
              disabled={isSaving}
            >
              {isSaving ? 'Saving...' : 'Save Configuration'}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
