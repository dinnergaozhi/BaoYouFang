import type { AuthSession } from './types';

const STORAGE_KEY = 'insurance-mall-auth-v3';

export function readSession(): AuthSession | null {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    if (!value) return null;
    const session = JSON.parse(value) as AuthSession;
    if (!session || typeof session.access_token !== 'string' || !session.access_token.trim()
      || session.token_type !== 'bearer' || !session.user
      || typeof session.user.id !== 'number') {
      clearSession();
      return null;
    }
    return session;
  } catch {
    window.localStorage.removeItem(STORAGE_KEY);
    return null;
  }
}

export function saveSession(session: AuthSession): void {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
}

export function clearSession(): void {
  window.localStorage.removeItem(STORAGE_KEY);
}
