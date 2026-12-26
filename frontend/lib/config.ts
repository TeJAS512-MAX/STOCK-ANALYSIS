const _resolvedApiBase = (): string => {
  const configured =
    process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_AETHER_API_URL;
  if (configured) return configured;
  if (typeof window !== "undefined") {
    const port = process.env.NEXT_PUBLIC_BACKEND_PORT || "8000";
    return `${window.location.protocol}//${window.location.hostname}:${port}`;
  }
  const ssrHost = process.env.NEXT_PUBLIC_API_HOST || "127.0.0.1";
  const ssrPort = process.env.NEXT_PUBLIC_BACKEND_PORT || "8000";
  return `http://${ssrHost}:${ssrPort}`;
};

export const API_BASE = _resolvedApiBase();

export const WS_BASE =
  process.env.NEXT_PUBLIC_WS_URL ||
  API_BASE.replace(/^http/i, "ws");

export const FINANCE_API_BASE = `${API_BASE}/api/v1/finance`;
