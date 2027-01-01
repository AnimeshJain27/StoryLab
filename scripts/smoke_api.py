"""Check the running StoryLab HTTP service without third-party clients."""

import argparse
import json
import math
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(url, path, body=None):
    headers = {"Content-Type": "application/json"} if body is not None else {}
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urlopen(Request(url + path, data=data, headers=headers), timeout=10) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--device", choices=("mps", "cpu"))
    parser.add_argument("--missing", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    target = 503 if args.missing else 200
    deadline = monotonic() + 30
    while monotonic() < deadline:
        try:
            status, body = request(url, "/health")
            if status == target:
                break
        except (URLError, ConnectionError, TimeoutError):
            # Docker can accept the TCP connection before Uvicorn is ready.
            pass
        sleep(0.25)
    else:
        raise RuntimeError(f"Service never returned HTTP {target} from /health.")

    health = json.loads(body)
    assert health["ready"] == (not args.missing)
    if args.device:
        assert health["device"] == args.device
    prompt = "Mira found a key inside a loaf of bread."
    if args.missing:
        assert request(url, "/generate", {"prompt": prompt})[0] == 503
        print("Missing bundle correctly reports unavailable.")
        return

    status, page = request(url, "/")
    assert status == 200 and b"Next-token probabilities" in page
    assert request(url, "/static/app.js")[0] == 200
    for invalid in (
        {"prompt": "   "}, {"prompt": " story" * 300}, {"prompt": prompt, "max_new_tokens": 65},
        {"prompt": prompt, "temperature": 2.1}, {"prompt": prompt, "top_p": 0},
    ):
        assert request(url, "/generate", invalid)[0] == 422, invalid

    results = []
    for cache in (False, True):
        status, body = request(
            url, "/generate", {"prompt": prompt, "max_new_tokens": 16, "temperature": 0, "cache": cache}
        )
        assert status == 200, body
        result = json.loads(body)
        assert isinstance(result["text"], str)
        assert 1 <= result["generated_tokens"] <= 16
        assert result["first_token_ms"] > 0
        assert result["device"] == health["device"] and result["revision"] == health["revision"]
        assert len(result["candidates"]) == 5
        assert result["probability_temperature"] == 1
        assert result["selected_first_id"] == result["candidates"][0]["id"]
        assert 0 < result["candidates"][1]["probability"] < 1
        assert math.isclose(
            sum(candidate["probability"] for candidate in result["candidates"]) + result["remaining_mass"],
            1, abs_tol=1e-6,
        )
        results.append(result)
    assert results[0]["text"] == results[1]["text"]
    assert results[0]["selected_first_id"] == results[1]["selected_first_id"]
    status, body = request(url, "/generate", {"prompt": prompt, "max_new_tokens": 4, "temperature": 0.7})
    assert status == 200, body
    print(f"{health['device']} {health['revision']} passed generation and API validation.")
    print(results[1]["text"])


if __name__ == "__main__":
    main()
