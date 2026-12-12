import time

import requests

RETRYABLE = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)


def download(session, url, **kwargs):
    for attempt in range(4):
        delay = 2 ** (attempt + 1)
        try:
            response = session.get(url, **kwargs)
        except RETRYABLE:
            if attempt == 3:
                raise
        else:
            if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                return response
            wait = response.headers.get("Retry-After", "")
            if wait.isdigit():
                delay = max(delay, int(wait))
        print(f"Retrying {url} in {delay} s", flush=True)
        time.sleep(delay)
