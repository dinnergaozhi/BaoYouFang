import { LockOutlined, MailOutlined, UserAddOutlined, UserOutlined } from '@ant-design/icons';
import { Alert, Button, Form, Input, Modal } from 'antd';
import { useEffect, useState } from 'react';

import { login, register } from './api';
import type { AuthSession, RegisterInput } from './types';

export type AuthMode = 'login' | 'register';

interface AuthFormProps {
  mode: AuthMode;
  onModeChange: (mode: AuthMode) => void;
  onSuccess: (session: AuthSession) => void;
}

interface AuthFormValues extends RegisterInput {
  confirmPassword?: string;
}

export function AuthForm({ mode, onModeChange, onSuccess }: AuthFormProps) {
  const [form] = Form.useForm<AuthFormValues>();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [registered, setRegistered] = useState(false);
  const isRegister = mode === 'register';

  useEffect(() => {
    form.resetFields();
    setError(null);
  }, [form, mode]);

  async function submit(values: AuthFormValues) {
    if (submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      if (isRegister) {
        await register({
          username: values.username.trim(),
          email: values.email.trim(),
          password: values.password,
          ...(values.displayName?.trim() ? { displayName: values.displayName.trim() } : {}),
        });
        setRegistered(true);
        onModeChange('login');
      } else {
        onSuccess(await login({ username: values.username.trim(), password: values.password }));
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '请求失败，请稍后重试');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <div className='auth-modal__header'>
        <h2>{isRegister ? '注册账号' : '登录'}</h2>
      </div>
      {registered && !isRegister ? (
        <Alert className='auth-modal__alert' type='success' showIcon message='注册成功，请登录' />
      ) : null}
      {error ? <Alert className='auth-modal__alert' type='error' showIcon message={error} /> : null}
      <Form<AuthFormValues> form={form} layout='vertical' onFinish={submit} requiredMark={false} disabled={submitting}>
        <Form.Item label='用户名' name='username' rules={[{ required: true, whitespace: true, message: '请输入用户名' }, { max: 80, message: '用户名最多 80 个字符' }]}>
          <Input prefix={<UserOutlined />} size='large' autoComplete='username' maxLength={80} />
        </Form.Item>
        {isRegister ? (
          <>
            <Form.Item label='邮箱' name='email' rules={[{ required: true, message: '请输入邮箱' }, { type: 'email', message: '请输入有效邮箱' }, { max: 160, message: '邮箱最多 160 个字符' }]}>
              <Input prefix={<MailOutlined />} size='large' autoComplete='email' maxLength={160} />
            </Form.Item>
            <Form.Item label='昵称（选填）' name='displayName' rules={[{ max: 100, message: '昵称最多 100 个字符' }]}>
              <Input prefix={<UserOutlined />} size='large' autoComplete='nickname' maxLength={100} />
            </Form.Item>
          </>
        ) : null}
        <Form.Item label='密码' name='password' rules={[{ required: true, message: '请输入密码' }, ...(isRegister ? [{ min: 6, message: '密码至少需要 6 位' }] : [])]}>
          <Input.Password prefix={<LockOutlined />} size='large' autoComplete={isRegister ? 'new-password' : 'current-password'} />
        </Form.Item>
        {isRegister ? (
          <Form.Item label='确认密码' name='confirmPassword' dependencies={['password']} rules={[
            { required: true, message: '请再次输入密码' },
            ({ getFieldValue }) => ({ validator(_, value) {
              return !value || getFieldValue('password') === value ? Promise.resolve() : Promise.reject(new Error('两次输入的密码不一致'));
            } }),
          ]}>
            <Input.Password prefix={<LockOutlined />} size='large' autoComplete='new-password' />
          </Form.Item>
        ) : null}
        <Button block size='large' type='primary' htmlType='submit' loading={submitting} icon={isRegister ? <UserAddOutlined /> : <LockOutlined />}>
          {isRegister ? '注册' : '登录'}
        </Button>
        <div className='auth-switch'>
          <Button type='link' disabled={submitting} onClick={() => { setRegistered(false); onModeChange(isRegister ? 'login' : 'register'); }}>
            {isRegister ? '已有账号，去登录' : '还没有账号？注册'}
          </Button>
        </div>
      </Form>
    </>
  );
}

interface AuthModalProps {
  open: boolean;
  onCancel: () => void;
  onSuccess: (session: AuthSession) => void;
}

export function AuthModal({ open, onCancel, onSuccess }: AuthModalProps) {
  const [mode, setMode] = useState<AuthMode>('login');
  useEffect(() => { if (!open) setMode('login'); }, [open]);
  return (
    <Modal open={open} title={null} footer={null} width={420} onCancel={onCancel} destroyOnHidden centered>
      <AuthForm mode={mode} onModeChange={setMode} onSuccess={onSuccess} />
    </Modal>
  );
}
