import { Alert, Button, Spin } from 'antd';
import { useCallback, useEffect, useState } from 'react';

import { AdvisorPage } from './AdvisorPage';
import { ApplicationPage } from './ApplicationPage';
import { ApiError, getCurrentUser } from './api';
import { AuthPage } from './AuthPage';
import { clearSession, readSession, saveSession } from './auth';
import { HomePage } from './HomePage';
import type { AuthSession } from './types';

function navigate(path: string, replace = false) {
  window.history[replace ? 'replaceState' : 'pushState']({}, '', path);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

function loginPath() {
  return `/login?returnTo=${encodeURIComponent(window.location.pathname + window.location.search)}`;
}

function returnPath() {
  const target = new URLSearchParams(window.location.search).get('returnTo');
  if (!target) return '/';
  try {
    const url = new URL(target, window.location.origin);
    return url.origin === window.location.origin && ['/advisor', '/apply'].includes(url.pathname)
      ? url.pathname + url.search : '/';
  } catch {
    return '/';
  }
}

function applyPath(target: { productId: string; planId: string; itemId: string }) {
  const params = new URLSearchParams({
    product_id: target.productId,
    plan_id: target.planId,
    item_id: target.itemId,
  });
  return `/apply?${params.toString()}`;
}

export default function App() {
  const [path, setPath] = useState(window.location.pathname);
  const [session, setSession] = useState<AuthSession | null>(() => readSession());
  const [verifiedKey, setVerifiedKey] = useState<string | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const token = session?.access_token;
  const protectedPage = path === '/advisor' || path === '/apply';
  const verificationKey = `${path}:${token ?? ''}`;

  useEffect(() => {
    const updatePath = () => setPath(window.location.pathname);
    window.addEventListener('popstate', updatePath);
    return () => window.removeEventListener('popstate', updatePath);
  }, []);

  useEffect(() => {
    const syncSession = (event: StorageEvent) => {
      if (event.storageArea === window.localStorage) {
        const stored = readSession();
        setSession((current) => current?.access_token === stored?.access_token ? current : stored);
      }
    };
    window.addEventListener('storage', syncSession);
    return () => window.removeEventListener('storage', syncSession);
  }, []);

  useEffect(() => {
    setAuthError(null);
    setVerifiedKey(null);
    if (!token) {
      const stored = readSession();
      if (stored) {
        setSession(stored);
        return;
      }
      if (protectedPage && window.location.pathname === path) navigate(loginPath(), true);
      return;
    }
    const controller = new AbortController();
    getCurrentUser(controller.signal)
      .then((user) => {
        if (controller.signal.aborted) return;
        const current = readSession();
        if (!current || current.access_token !== token) return;
        const validated = { ...current, user };
        saveSession(validated);
        setSession(validated);
        setVerifiedKey(verificationKey);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        if (reason instanceof ApiError && reason.status === 401) {
          clearSession();
          setSession(null);
          if (protectedPage) navigate(loginPath(), true);
          return;
        }
        setAuthError(reason instanceof Error ? reason.message : '身份验证失败，请稍后重试');
      });
    return () => controller.abort();
  }, [token, path, protectedPage, verificationKey, retry]);

  function authenticated(nextSession: AuthSession) {
    saveSession(nextSession);
    setSession(nextSession);
  }

  function logout() {
    clearSession();
    setSession(null);
    if (path === '/advisor' || path === '/apply') navigate('/');
  }

  const sessionExpired = useCallback(() => {
    const target = loginPath();
    clearSession();
    setSession(null);
    setVerifiedKey(null);
    navigate(target, true);
  }, []);

  if (path === '/login' || path === '/register') {
    return (
      <AuthPage
        mode={path === '/register' ? 'register' : 'login'}
        onModeChange={(mode) => navigate(`/${mode}${window.location.search}`, true)}
        onSuccess={(nextSession) => {
          const target = returnPath();
          authenticated(nextSession);
          navigate(target, true);
        }}
        onBack={() => navigate('/')}
      />
    );
  }

  if (protectedPage && (!session || verifiedKey !== verificationKey)) {
    return (
      <main className='auth-status' aria-live='polite'>
        {authError ? (
          <Alert type='error' showIcon message='身份验证失败' description={authError} action={
            <Button onClick={() => setRetry((value) => value + 1)}>重试</Button>
          } />
        ) : <Spin tip='正在验证身份'><div className='auth-status__loading' /></Spin>}
        <Button type='link' onClick={() => navigate('/')}>返回商城</Button>
      </main>
    );
  }

  if (path === '/advisor' && session) {
    return (
      <AdvisorPage
        session={session}
        onBack={() => navigate('/')}
        onSessionExpired={sessionExpired}
        onApplyProduct={(target) => navigate(applyPath(target))}
      />
    );
  }

  if (path === '/apply' && session) {
    return (
      <ApplicationPage
        session={session}
        onBack={() => navigate('/advisor')}
        onSessionExpired={sessionExpired}
      />
    );
  }

  return (
    <HomePage
      session={verifiedKey === verificationKey ? session : null}
      initialAuthOpen={path === '/advisor' || path === '/apply'}
      onAuthenticated={authenticated}
      onLogout={logout}
      onConsult={() => navigate('/advisor')}
    />
  );
}
