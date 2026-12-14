import httpx
from mineru import MinerU
from mineru._zip import parse_zip
from mineru.models import ExtractResult


class RetryingMinerU(MinerU):
    """Retry the SDK result download without resubmitting the PDF."""

    def _download_and_parse(self, result: ExtractResult) -> ExtractResult:
        url = result.zip_url
        assert url is not None

        # This SDK hook runs only after the extraction task has completed.
        download_routes = (True, False, True)
        for attempt, trust_env in enumerate(download_routes, start=1):
            try:
                response = httpx.get(
                    url,
                    follow_redirects=True,
                    timeout=httpx.Timeout(30.0, read=300.0),
                    trust_env=trust_env,
                )
            except (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                if attempt == len(download_routes):
                    raise RuntimeError(
                        f"MinerU 已完成解析，但下载结果失败：{result.filename}（任务 {result.task_id}）"
                    ) from exc
            else:
                response.raise_for_status()
                parsed = parse_zip(response.content, task_id=result.task_id, filename=result.filename)
                parsed.zip_url = url
                return parsed
