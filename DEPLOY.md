# Deployment Guide

This project ships with everything needed to deploy on either
**[Render.com](#deploying-to-rendercom)** or
**[Hugging Face Spaces](#deploying-to-hugging-face-spaces)**. The exact same
`Dockerfile` + `start.sh` work on both platforms.

| | Render (free) | Hugging Face Spaces (free) |
|---|---|---|
| RAM | 512 MB | 16 GB |
| CPU | 0.1 vCPU | 2 vCPU |
| Whisper model | `tiny` (72 MB) | `base` (139 MB) |
| Sleeps when idle? | Yes, after 15 min | Yes, after ~10 min |
| Credit card? | No | No |
| Deploy method | Blueprint (`render.yaml`) | Git push to Space repo |
| Setup effort | ⭐ Easiest | Easy |

**TL;DR:** if you want the simplest possible deploy, go with **Render**. If you
want more RAM and faster Whisper, go with **HF Spaces**.

---

# Deploying to Render.com

The repo contains a `render.yaml` Blueprint — Render reads it and provisions
the service automatically. Nothing else to configure.

## Step 1 — Sign up

1. Go to <https://render.com> and sign in with your GitHub account (fastest).
2. Authorize Render to read your GitHub repositories when prompted.

## Step 2 — Create a Blueprint from the repo

1. Click **New +** (top right) → **Blueprint**.
2. Select the repository **`sakshigupta372/audio_support_agent`**.
3. Render will detect `render.yaml` and show a preview:
   - Service name: `audio-support-agent`
   - Type: **Web Service** (Docker)
   - Plan: **Free** (512 MB RAM)
   - Whisper model: **tiny** (fits in free tier)
4. Click **Apply**.

## Step 3 — Add your OpenAI key (optional)

1. Once created, open the service → **Environment** tab.
2. Find `OPENAI_API_KEY` (already listed but empty).
3. Click **Edit**, paste your `sk-...` key, click **Save Changes**.
4. Render will redeploy automatically.

> No OpenAI credit? Skip this step — the agent auto-detects a missing or
> quota-exhausted key and falls back to serving RAG results directly.

## Step 4 — Watch the build

1. Open the service → **Events** tab (auto-refreshes).
2. First deploy takes **~8–12 min** on the free tier (installing torch,
   downloading Whisper tiny).
3. Look for "Deploy live" → your app is up at:
   `https://audio-support-agent.onrender.com` (or a similar auto-generated URL
   shown in the header).

## Step 5 — Use the deployed app

- **Sidebar → Check Server Status** should show *All components ready*.
- **Text Chat tab** → try *"What is your return policy?"*
- **Audio Chat tab** → upload a short `.wav` / `.mp3` file (mic recording
  won't work in the cloud — that's a browser/OS limit).

## Render caveats

- **Free tier sleeps after 15 min idle.** The first request after a sleep
  takes ~30–60 s to wake up. Upgrade to Starter ($7/mo) to keep it warm.
- **Whisper `tiny` is less accurate than `base`.** If you move to a Starter
  plan, edit `render.yaml`, change `WHISPER_MODEL: tiny` to `base` in both
  places, and push — Render will rebuild.
- **Cold-start memory pressure.** If the service OOMs on boot, upgrade the
  plan or make sure `WHISPER_MODEL: tiny` is set.

---

# Deploying to Hugging Face Spaces

This project ships with everything needed to deploy on
[Hugging Face Spaces](https://huggingface.co/spaces) using the **Docker SDK**.
FastAPI and Streamlit run together inside a single container:

- Streamlit UI is exposed on port **7860** (what visitors see).
- FastAPI backend runs internally on port **8000** and is called by the UI.

## What's already in the repo

| File | Purpose |
|------|---------|
| `Dockerfile` | Builds a container with Python 3.12, `ffmpeg`, all deps, and the Whisper `base` model pre-downloaded |
| `start.sh` | Launches FastAPI in the background, waits for `/health`, then starts Streamlit in the foreground on port 7860 |
| `.gitattributes` | Forces `start.sh` and `Dockerfile` to LF endings so they run correctly in the Linux container |
| `README.md` (YAML header) | Tells HF Spaces this is a Docker SDK Space bound to port 7860 |

You do **not** need to write any additional deployment code.

---

## Step 1 — Create the Hugging Face Space

1. Sign in / sign up at <https://huggingface.co>.
2. Go to <https://huggingface.co/new-space>.
3. Fill the form:
   - **Owner**: your HF username
   - **Space name**: `audio-support-agent` (or whatever you like)
   - **License**: `mit`
   - **Space SDK**: **Docker** → **Blank**
   - **Space hardware**: `CPU basic` (free, 2 vCPU / 16 GB RAM — enough for Whisper base)
   - **Visibility**: Public
4. Click **Create Space**. HF will give you a git URL that looks like:
   `https://huggingface.co/spaces/<your-username>/audio-support-agent`

## Step 2 — Add the Space as a git remote and push

Run these from the project root (`audio_support_agent/`). Replace
`<your-username>` with your Hugging Face username.

```powershell
# Add HF as a second remote (alongside GitHub)
git remote add hf https://huggingface.co/spaces/<your-username>/audio-support-agent

# First push. HF will ask for credentials:
#   Username: your HF username
#   Password: a HF Access Token with 'write' scope
#             (create one at https://huggingface.co/settings/tokens)
git push hf main
```

From now on, every time you want to redeploy:

```powershell
git push hf main           # updates the HF Space
git push origin main       # updates GitHub
```

Or, if you want a single command:

```powershell
git remote set-url --add --push origin https://github.com/sakshigupta372/audio_support_agent.git
git remote set-url --add --push origin https://huggingface.co/spaces/<your-username>/audio-support-agent
git push                   # pushes to BOTH remotes at once
```

## Step 3 — Add your OpenAI API key as a Space secret

The `.env` file is `.gitignore`d and is **not** pushed to HF. You set the key
directly in the Space so it lives as a secret environment variable.

1. Open your Space → **Settings** → scroll to **Variables and secrets**.
2. Click **New secret**.
   - **Name**: `OPENAI_API_KEY`
   - **Value**: your key (starts with `sk-...`)
3. Click **Save**. The Space will restart automatically and inject the key.

Optional secrets you can also add (defaults are fine if you skip them):

| Name | Default | Purpose |
|------|---------|---------|
| `WHISPER_MODEL` | `base` | STT model size (`tiny` / `base` / `small` / `medium` / `large`) |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | LLM model |
| `LLM_TEMPERATURE` | `0.7` | LLM temperature |
| `EDGE_TTS_VOICE` | `en-US-AriaNeural` | TTS voice |

> **Don't have OpenAI credit?** No problem — the agent auto-detects a missing
> or quota-exhausted key and falls back to serving RAG results directly. The
> app stays fully usable.

## Step 4 — Watch the build

1. In your Space, click the **Logs** tab.
2. First build takes ~5–8 minutes (installing torch, downloading Whisper).
3. Subsequent builds are ~1–2 minutes (Docker layer cache).
4. When you see `Application startup complete` followed by
   `You can now view your Streamlit app in your browser`, click **App** at
   the top — that's your live UI.

## Step 5 — Use the deployed app

Once the Space is running, visit:
`https://<your-username>-audio-support-agent.hf.space`

- **Sidebar → Check Server Status** → should show *All components ready*.
- **Text Chat tab** → try *"What is your return policy?"*
- **Audio Chat tab** → upload a `.wav` / `.mp3` file (mic recording will not
  work in the cloud, but file upload does; the sidebar warning about
  `sounddevice` is expected and harmless).
- **Health Monitor tab** → shows per-component ready state.

The FastAPI Swagger docs are internal to the container and are not exposed on
Spaces (only port 7860 is public). All access happens through the Streamlit UI.

---

## Optional: auto-deploy from GitHub

If you want every push to your GitHub `main` to automatically ship to HF
Spaces, add this GitHub Action at `.github/workflows/sync-to-hf.yml`:

```yaml
name: Sync to Hugging Face Space
on:
  push:
    branches: [main]
  workflow_dispatch:
jobs:
  sync:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
          lfs: true
      - name: Push to HF Space
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          HF_USER: <your-username>
          HF_SPACE: audio-support-agent
        run: |
          git push --force \
            https://$HF_USER:$HF_TOKEN@huggingface.co/spaces/$HF_USER/$HF_SPACE \
            main
```

Then add a repository secret named `HF_TOKEN` (from
<https://huggingface.co/settings/tokens>, with `write` scope) at:
GitHub repo → **Settings → Secrets and variables → Actions → New repository secret**.

---

## Troubleshooting

**Build fails on `pip install`**
- Check the build log for the offending package.
- Whisper + torch together need ~5 GB during the build. HF free tier has enough.

**Space shows "Runtime Error" and won't start**
- Check the **Logs** tab. Most common cause: missing `OPENAI_API_KEY`. That
  is not fatal (the agent falls back to RAG), but if you added it wrong (e.g.
  typo in the secret name), remove and re-add it.

**Streamlit says the API server is unreachable**
- Wait ~90 seconds after "Container running" — the Whisper model has to load
  into memory before FastAPI reports healthy.

**Audio upload returns an error**
- Make sure the file is a supported format (`wav`, `mp3`, `ogg`, `flac`).
- Very long clips (>1 min) may time out. Keep test clips short.

**Cold-start latency**
- After ~10 minutes of no traffic, HF free tier puts the Space to sleep. The
  next request wakes it (adds ~30 s). Upgrade to a paid CPU tier to keep
  the Space always-on.
