# Deploy the text-only demo to a free Hugging Face Space

The user runs every push (see the project's rules). Steps:

1. Create a Space on huggingface.co: SDK "Docker", hardware "CPU basic" (free).
2. In the Space settings, add secrets: `GROQ_API_KEY` (and optionally `GEMINI_API_KEY`, `OPENROUTER_API_KEY`).
3. Build the Space folder from this repo:
   ```powershell
   powershell -File deploy/hf-space/build.ps1 -Out E:\Projects\_deploy\ganitguru-space
   ```
4. In that folder: `git init`, `git remote add space https://huggingface.co/spaces/<user>/<space>`, commit, push.
5. Open `https://<user>-<space>.hf.space/exam`, press "Load demo exam", then "Mark typed copies".

Typed copies, the review queue, the tutor's practice sets and exports work without any API key.
The LLM second opinion and the LLM tutor agent need `GROQ_API_KEY`. Scanned copies need ENABLE_VISION=true
and a vision model (off in this demo). Data is stored in /tmp and resets when the Space restarts.
