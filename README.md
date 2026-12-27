# Slack AWS RAG Assistant

A serverless Retrieval-Augmented Generation (RAG) Slack bot built on **AWS Lambda (Python)**. It indexes messages posted in Slack channels into **Pinecone** and answers user questions based on that channel history using **Google Gemini**.

## How It Works

1. **Data Ingestion:**
   * New messages posted in invited Slack channels (`message.channels`) are sent to AWS Lambda in real time.
   * Existing channel history can be backfilled on demand via Slack's `conversations.history` API.
   * Lambda cleans mention tags, skips bot/question noise, and upserts messages to **Pinecone**, where `llama-text-embed-v2` automatically converts `chunk_text` into 768-dimensional vectors.

2. **Question Answering (RAG):**
   * When a user `@mentions` the bot in a channel (`app_mention`) or sends a direct message (`message.im`), Lambda queries Pinecone's `/documents/search` endpoint for the top 5 semantically matching messages.
   * The retrieved messages and question are sent to **Google Gemini** (`gemini-3.5-flash-lite` with automatic fallback across available Flash/Hydrogen models).
   * Lambda posts the grounded answer back to Slack via `chat.postMessage`.
## Architecture
!(architecture.jpeg)

![architecture](architecture.jpeg)

## Tech Stack

* **Backend:** AWS Lambda (Python 3, zero external `pip` dependencies—uses built-in `urllib`) + Lambda Function URL
* **Chat Interface:** Slack Events API & Web API
* **Vector Database & Embeddings:** Pinecone Serverless Documents API (`2026-07`) with `llama-text-embed-v2` (`768` dimensions, `cosine`)
* **LLM:** Google Gemini API (`generativelanguage.googleapis.com`)

## Setup Guide

### 1. Slack App Configuration
1. Create a new app at [api.slack.com/apps](https://api.slack.com/apps).
2. Under **OAuth & Permissions -> Bot Token Scopes**, add:
   * `app_mentions:read`
   * `channels:history`
   * `channels:read`
   * `chat:write`
   * `im:history`
3. Install the app to your workspace and copy the **Bot User OAuth Token** (`xoxb-...`).
4. Under **Socket Mode**, ensure **Enable Socket Mode** is **Off**.
5. Under **Event Subscriptions**:
   * Toggle **Enable Events** to **On** and set **Request URL** to your AWS Lambda Function URL.
   * Under **Subscribe to bot events**, add `app_mention`, `message.channels`, and `message.im`, then save changes.
6. Invite the bot to your target channel in Slack using `/invite @YourBotName`.

### 2. Pinecone Index Setup
1. Create a Serverless index in [app.pinecone.io](https://app.pinecone.io/).
2. Configure the schema with **Integrated embedding** (`llama-text-embed-v2`, `768` dimensions, `cosine`) mapped to the `chunk_text` field.
3. Copy your **API Key** (`pcsk_...`) and **Index Host URL** (`https://...pinecone.io`).

### 3. AWS Lambda Configuration
1. Create a Python Lambda function and enable a **Function URL** (Auth type: `NONE`).
2. Under **Configuration -> General configuration**, set **Timeout** to `1 min 0 sec` and **Memory** to `256 MB`.
3. Under **Configuration -> Environment variables**, add:
   * `SLACK_BOT_TOKEN` = `xoxb-...`
   * `GEMINI_API_KEY` = `AIza...`
   * `PINECONE_API_KEY` = `pcsk_...`
   * `PINECONE_HOST` = `https://your-index-host.pinecone.io`
4. Deploy `lambda_function.py`.

## Backfilling Existing Channel Messages

To index messages that were posted before the bot was connected, run a test event in the AWS Lambda console with:

```json
{
  "action": "fetch_history",
  "channel_id": "YOUR_CHANNEL_ID"
}


.
├── lambda_function.py   # AWS Lambda handler 
├── README.md            # Project documentation
└── .gitignore           # Excludes .env, Python cache, and virtual environments
