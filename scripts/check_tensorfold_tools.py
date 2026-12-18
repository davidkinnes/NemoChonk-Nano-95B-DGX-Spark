"""Verify native function calling with synthetic weather data. No tool runs."""
import argparse
import json
import urllib.error
import urllib.request


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
USER = {"role": "user", "content": "Call get_weather for Paris now. Use exactly Paris as the city."}


def request(url, messages, stream=False, choice="auto"):
    data = dict(model="NemoChonk-Nano-95B-A7B-Preview", temperature=0, max_tokens=256,
                messages=messages, tools=[TOOL], tool_choice=choice, stream=stream)
    req = urllib.request.Request(url + "/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        if not stream:
            result = json.load(response)["choices"][0]
            return result["finish_reason"], result["message"]
        calls = []
        finish = None
        for line in response:
            if line.strip() == b"data: [DONE]":
                return finish, {"tool_calls": calls}
            if line.startswith(b"data: "):
                for item in json.loads(line[6:])["choices"]:
                    for call in item["delta"].get("tool_calls", []):
                        if call.pop("index") != len(calls):
                            raise RuntimeError("Unexpected streamed tool index")
                        calls.append(call)
                    finish = item.get("finish_reason") or finish
        raise RuntimeError("Missing end of stream")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    url = parser.parse_args().url.rstrip("/")
    for stream in (False, True):
        finish, message = request(url, [USER], stream=stream)
        calls = message.get("tool_calls") or []
        if finish != "tool_calls" or len(calls) != 1:
            raise RuntimeError(f"Expected one function call, received {len(calls)} with {finish}")
        call = calls[0]
        function = call["function"]
        if (not call.get("id") or call["type"] != "function" or function["name"] != "get_weather"
                or json.loads(function["arguments"]) != {"city": "Paris"}):
            raise RuntimeError("Invalid function name, ID or arguments")
        print("SSE" if stream else "JSON", "returned a valid get_weather call")

    messages = [USER, {"role": "assistant", "content": None, "tool_calls": calls},
                {"role": "tool", "tool_call_id": call["id"], "content": '{"temperature_c":17}'},
                {"role": "user", "content": "What was the temperature? Reply with just the number."}]
    finish, answer = request(url, messages, choice="none")
    if finish != "stop" or answer.get("tool_calls") or "17" not in (answer.get("content") or ""):
        raise RuntimeError("Tool result or tool_choice=none failed")
    print("Synthetic result returned to the model with tool calls disabled")
    try:
        request(url, [USER], choice="required")
    except urllib.error.HTTPError as exc:
        if exc.code != 400 or b"tool_choice" not in exc.read():
            raise
    else:
        raise RuntimeError("Unsupported tool_choice was accepted")
    print("Unsupported tool_choice correctly rejected")


if __name__ == "__main__":
    main()
