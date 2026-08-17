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
      setApiKey(''); // clear input after save for security
    } catch (err) {
      setStatusMsg({ type: 'error', text: (err as Error).message });
    }
    setIsSaving(false);
  };

  return (
    <div className="admin-page" style={{ padding: '40px', maxWidth: '600px', margin: '0 auto', fontFamily: 'Inter, sans-serif' }}>
      <button 
        onClick={onBack}
        style={{ background: 'none', border: 'none', cursor: 'pointer', marginBottom: '30px', fontWeight: 600, color: '#666' }}
      >
        ← Back to App
      </button>
      
      <h1 style={{ fontSize: '32px', letterSpacing: '-1px', marginBottom: '10px' }}>AI Provider Settings</h1>
      <p style={{ color: '#666', marginBottom: '32px' }}>
        Configure the backend AI engine. Numora supports any provider (OpenAI, Anthropic, Gemini, Groq, local models) via LiteLLM.
      </p>

      {isLoading ? (
        <div style={{ opacity: 0.5 }}>Loading configuration...</div>
      ) : (
        <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label style={{ fontWeight: 600, fontSize: '14px' }}>Provider</label>
            <select 
              value={provider} 
              onChange={(e) => setProvider(e.target.value)}
              style={{ padding: '12px 16px', borderRadius: '12px', border: '1px solid #ddd', fontSize: '16px', outline: 'none' }}
            >
              <option value="gemini">Google Gemini</option>
              <option value="openai">OpenAI</option>
              <option value="anthropic">Anthropic</option>
              <option value="groq">Groq</option>
              <option value="ollama">Local (Ollama)</option>
              <option value="custom">Custom LiteLLM Provider</option>
            </select>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label style={{ fontWeight: 600, fontSize: '14px' }}>Model ID</label>
            <input 
              type="text" 
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              placeholder="e.g. gemini-1.5-pro, gpt-4o, claude-3-5-sonnet-20240620"
              style={{ padding: '12px 16px', borderRadius: '12px', border: '1px solid #ddd', fontSize: '16px', outline: 'none' }}
            />
            <span style={{ fontSize: '12px', color: '#888' }}>Must match the model ID expected by LiteLLM for the selected provider.</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label style={{ fontWeight: 600, fontSize: '14px' }}>
              API Key {hasApiKey && !apiKey && <span style={{ color: '#00cc88', fontWeight: 400 }}>(Currently Set ✅)</span>}
            </label>
            <input 
              type="password" 
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={hasApiKey ? "Leave blank to keep existing key" : "Enter API key"}
              style={{ padding: '12px 16px', borderRadius: '12px', border: '1px solid #ddd', fontSize: '16px', outline: 'none' }}
            />
          </div>

          {statusMsg && (
            <div style={{ 
              padding: '12px 16px', 
              borderRadius: '12px', 
              background: statusMsg.type === 'success' ? '#e6fff0' : '#ffe6e6',
              color: statusMsg.type === 'success' ? '#008a5b' : '#cc0000',
              fontSize: '14px',
              fontWeight: 500
            }}>
              {statusMsg.text}
            </div>
          )}

          <button 
            type="submit" 
            disabled={isSaving}
            style={{
              padding: '14px 24px',
              background: '#000',
              color: '#fff',
              border: 'none',
              borderRadius: '12px',
              fontSize: '16px',
              fontWeight: 600,
              cursor: isSaving ? 'wait' : 'pointer',
              opacity: isSaving ? 0.7 : 1,
              marginTop: '8px'
            }}
          >
            {isSaving ? 'Saving...' : 'Save Configuration'}
          </button>
        </form>
      )}
    </div>
  );
}
