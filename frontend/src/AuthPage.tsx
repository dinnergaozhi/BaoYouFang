import { ArrowLeftOutlined, SafetyCertificateOutlined } from '@ant-design/icons';
import { Button } from 'antd';

import { AuthForm } from './AuthModal';
import type { AuthMode } from './AuthModal';
import type { AuthSession } from './types';

interface AuthPageProps {
  mode: AuthMode;
  onModeChange: (mode: AuthMode) => void;
  onSuccess: (session: AuthSession) => void;
  onBack: () => void;
}

export function AuthPage({ mode, onModeChange, onSuccess, onBack }: AuthPageProps) {
  return (
    <main className='auth-page'>
      <div className='auth-page__nav'>
        <span className='brand'><span className='brand__mark'><SafetyCertificateOutlined /></span><strong>保有方</strong></span>
        <Button type='text' icon={<ArrowLeftOutlined />} onClick={onBack}>返回商城</Button>
      </div>
      <div className='auth-page__form'>
        <AuthForm mode={mode} onModeChange={onModeChange} onSuccess={onSuccess} />
      </div>
    </main>
  );
}
