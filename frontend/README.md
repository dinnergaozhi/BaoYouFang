# 保有方前端

React + Ant Design 保险商城和智能客服前端。

已接入登录、注册和身份验证请求；实际可用性取决于后端认证接口。

## 登录与鉴权接口

登录弹窗及 `/login`、`/register` 页面共用表单。注册成功后回到登录表单，不自动登录。

- `POST /api/v1/auth/login`：JSON 请求 `{ username, password }`；返回 `{ access_token, token_type, expires_in, user }`，`token_type` 为 `bearer`，`expires_in` 为秒数。
- `POST /api/v1/auth/register`：JSON 请求 `{ username, password, email, displayName? }`；成功返回 JSON 对象（例如用户信息）或 `204`。确认密码仅在前端校验，不发送。
- `GET /api/v1/auth/me`：携带 `Authorization: Bearer <access_token>`；直接返回 `{ id, username, email, displayName }`，不包裹 `user` 或 `data`。`id` 为数字，`displayName` 可为 `null`。
- 错误返回非 2xx 状态及 `{ message: 错误说明 }` 或 `{ detail: 错误说明 }`；无效或过期凭证返回 `401`。

进入 `/advisor`、`/apply` 前，先通过 `/auth/me` 验证身份，验证成功才加载页面及其数据。登录失效后跳转登录页，重新登录可回到原地址；网络错误可重试。聊天（含 SSE）和业务接口统一携带 Bearer 凭证，不再发送 `x-user-id`。

后端须实现以上接口，并从经过验证的凭证中解析用户身份，再检查资源归属；前端页面检查不能替代服务端鉴权。旧版演示登录缓存不再使用。

## 本地运行

```powershell
docker compose up frontend --build
```

访问：

```text
http://localhost:5173
```

## 后端地址配置

本地开发默认代理到 `http://127.0.0.1:8001`。如需覆盖，复制 `.env.example` 为 `.env.local` 后修改 `VITE_BACKEND_HOST` 和 `VITE_BACKEND_PORT`。

容器运行时通过 `BACKEND_HOST` 和 `BACKEND_PORT` 配置 Nginx 代理目标，默认值为 `backend:8001`。
