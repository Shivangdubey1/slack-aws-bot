import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
PINECONE_HOST = os.environ.get("PINECONE_HOST", "").strip().rstrip("/")
if PINECONE_HOST and not PINECONE_HOST.startswith("http"):
    PINECONE_HOST = f"https://{PINECONE_HOST}"

PINECONE_NAMESPACE = "__default__"
GEMINI_MODEL = "gemini-3.5-flash-lite"


def http_json(url: str, method: str = "GET", headers: dict | None = None, payload: dict | None = None) -> dict:
    """Make an HTTP JSON request using Python's built-in urllib."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clean_slack_text(text: str) -> str:
    """Remove Slack user/bot mention tags like <@U0123ABC>."""
    return re.sub(r"<@[A-Z0-9]+>", "", text).strip()


# 1. Slack Helpers

def fetch_channel_history(channel_id: str, max_pages: int = 5) -> list[dict]:
    """Fetch human-posted non-question messages from a Slack channel."""
    messages = []
    cursor = None

    for _ in range(max_pages):
        params = {"channel": channel_id, "limit": 200}
        if cursor:
            params["cursor"] = cursor

        url = f"https://slack.com/api/conversations.history?{urllib.parse.urlencode(params)}"
        data = http_json(url, headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"})
        if not data.get("ok"):
            raise RuntimeError(f"Slack API error: {data.get('error')}")

        for msg in data.get("messages", []):
            raw_text = msg.get("text", "")
            if "bot_id" in msg or msg.get("subtype") or "<@" in raw_text:
                continue
            cleaned = clean_slack_text(raw_text)
            if not cleaned:
                continue

            messages.append({
                "_id": f"{channel_id}_{msg['ts']}",
                "chunk_text": cleaned,
                "message_text": cleaned,
                "channel_id": channel_id,
                "user": msg.get("user", "unknown"),
                "ts": msg["ts"],
            })

        cursor = data.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break

    return messages


def post_slack_reply(channel_id: str, text: str) -> None:
    """Post the bot's answer directly in the Slack channel."""
    url = "https://slack.com/api/chat.postMessage"
    data = http_json(
        url,
        method="POST",
        headers={
            "Authorization": f"Bearer {SLACK_BOT_TOKEN}",
            "Content-Type": "application/json",
        },
        payload={"channel": channel_id, "text": text},
    )
    if not data.get("ok"):
        raise RuntimeError(f"Slack postMessage error: {data.get('error')}")


# 2. Pinecone Documents API Helpers

def pinecone_headers() -> dict:
    return {
        "Api-Key": PINECONE_API_KEY,
        "Content-Type": "application/json",
        "X-Pinecone-Api-Version": "2026-07",
    }


def upsert_to_pinecone(documents: list[dict]) -> int:
    """Upsert Slack message documents to Pinecone in batches of 96."""
    if not documents:
        return 0
    url = f"{PINECONE_HOST}/namespaces/{PINECONE_NAMESPACE}/documents/upsert"
    for i in range(0, len(documents), 96):
        http_json(url, method="POST", headers=pinecone_headers(), payload={"documents": documents[i:i + 96]})
    return len(documents)


def search_pinecone(query: str, top_k: int = 5) -> list[str]:
    """Search Pinecone by meaning using the integrated llama-text-embed-v2 model."""
    url = f"{PINECONE_HOST}/namespaces/{PINECONE_NAMESPACE}/documents/search"
    res = http_json(
        url,
        method="POST",
        headers=pinecone_headers(),
        payload={
            "top_k": top_k,
            "score_by": [{"type": "embed", "fields": ["chunk_text"], "query": query}],
            "include_fields": ["message_text", "channel_id", "user", "ts"],
        },
    )
    contexts = []
    for match in res.get("matches", []):
        text = match.get("message_text") or match.get("fields", {}).get("message_text")
        if text:
            contexts.append(text)
    return contexts


# 3. Gemini Answer Helper

def find_working_gemini_models() -> list[str]:
    """Return available Gemini models for this API key, fastest first."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    data = http_json(url)
    models = [
        m.get("name", "").replace("models/", "")
        for m in data.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and any(k in m.get("name", "").lower() for k in ("lite", "flash", "hydrogen"))
    ]
    lite = [m for m in models if "lite" in m.lower()]
    others = [m for m in models if "lite" not in m.lower()]
    return lite + others


def ask_gemini(question: str, contexts: list[str]) -> str:
    """Generate a grounded answer using Gemini, falling back across models on 404/408/429/503."""
    if not contexts:
        return "I couldn't find any relevant messages in the Slack data."

    joined_context = "\n---\n".join(contexts)
    prompt = (
        "You are a helpful Slack assistant. Answer the user's question using ONLY the Slack "
        "messages provided below. If the answer is not in those messages, say you don't have that information.\n\n"
        f"Slack Messages:\n{joined_context}\n\n"
        f"Question: {question}"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 2048, "temperature": 0.2},
    }

    candidates = [GEMINI_MODEL]
    tried = set()

    for model in candidates:
        if model in tried:
            continue
        tried.add(model)
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
            res = http_json(url, method="POST", headers={"Content-Type": "application/json"}, payload=payload)
            parts = res["candidates"][0]["content"].get("parts", [])
            answer_text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if answer_text:
                print("GEMINI_SUCCESS_MODEL:", model)
                return answer_text
            continue
        except (urllib.error.HTTPError, TimeoutError) as e:
            code = getattr(e, "code", 408)
            if code in (404, 408, 429, 503):
                print(f"GEMINI_FALLBACK ({code}) from {model}")
                if len(candidates) == 1:
                    candidates.extend(find_working_gemini_models()[:4])
                continue
            raise RuntimeError(f"Gemini HTTP {code}: {e.read().decode('utf-8')}")

    return "Gemini is temporarily busy right now—please ask again in a few seconds."


# 4. Lambda Entry Point 

def parse_body(event: dict) -> dict:
    if "body" not in event:
        return event
    raw = event.get("body") or "{}"
    return json.loads(raw) if isinstance(raw, str) else raw


def lambda_handler(event, context):
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    if "x-slack-retry-num" in headers:
        return {"statusCode": 200, "body": json.dumps({"status": "ignored_retry"})}

    body = parse_body(event)
    print("INCOMING_EVENT:", json.dumps({
        "body_type": body.get("type"),
        "event_type": body.get("event", {}).get("type"),
        "channel_type": body.get("event", {}).get("channel_type"),
        "text": body.get("event", {}).get("text"),
    }))

    # Slack URL verification handshake
    if body.get("type") == "url_verification":
        return {"statusCode": 200, "body": json.dumps({"challenge": body.get("challenge")})}

    # Manual backfill via Lambda Test tab
    if body.get("action") == "fetch_history":
        docs = fetch_channel_history(body["channel_id"])
        count = upsert_to_pinecone(docs)
        return {"statusCode": 200, "body": json.dumps({"indexed_count": count})}

    # Live Slack events
    if body.get("type") == "event_callback":
        slack_event = body.get("event", {})
        if "bot_id" in slack_event or slack_event.get("subtype"):
            return {"statusCode": 200, "body": json.dumps({"status": "ignored_bot"})}

        event_type = slack_event.get("type")
        channel_type = slack_event.get("channel_type")
        raw_text = slack_event.get("text", "")
        cleaned = clean_slack_text(raw_text)

        is_question = (
            (event_type == "app_mention")
            or (event_type == "message" and channel_type == "im")
        )

        if is_question and cleaned:
            contexts = search_pinecone(cleaned, top_k=5)
            print("PINECONE_MATCHES:", len(contexts))
            answer = ask_gemini(cleaned, contexts)
            post_slack_reply(slack_event["channel"], answer)

        elif event_type == "message" and cleaned and "<@" not in raw_text:
            doc = {
                "_id": f"{slack_event['channel']}_{slack_event['ts']}",
                "chunk_text": cleaned,
                "message_text": cleaned,
                "channel_id": slack_event["channel"],
                "user": slack_event.get("user", "unknown"),
                "ts": slack_event["ts"],
            }
            upsert_to_pinecone([doc])

    return {"statusCode": 200, "body": json.dumps({"status": "ok"})}
