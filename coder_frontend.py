import requests
import streamlit as st
import json
import uuid

st.set_page_config(
    page_title="Coder Agent UI",
    page_icon="💻",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    .small-muted {
        color: #6b7280;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💻 Coder Agent Frontend")
st.caption("Streamlit UI for your FastAPI backend at `/chat`.")

# ── Session state initialisation ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "backend_url" not in st.session_state:
    st.session_state.backend_url = "http://localhost:8000"
if "thread_id" not in st.session_state:
    # Each browser session gets its own conversation thread
    st.session_state.thread_id = str(uuid.uuid4())


# ── Streaming helper ──────────────────────────────────────────────────────────
def stream_from_backend(query: str):
    """
    Opens a streaming POST to /chat and yields parsed SSE event dicts.

    Each dict has at minimum a "type" key:
      {"type": "status", "message": "📋 Planning..."}
      {"type": "token",  "content": "def "}
      {"type": "final",  "reply":   "### Final Code\n..."}
      {"type": "error",  "message": "Something went wrong"}
    """
    url = f"{st.session_state.backend_url}/chat"
    with requests.post(
        url,
        json={
            "query":     query,
            "thread_id": st.session_state.thread_id,
        },
        stream=True,       # ← keeps the connection open for SSE
        timeout=300,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():          # reads line-by-line
            if not raw_line:
                continue
            line = raw_line.decode("utf-8")
            if not line.startswith("data: "):       # SSE format
                continue
            data = line[6:].strip()
            if data == "[DONE]":                    # sentinel from backend
                return
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Connection")
    url_input = st.text_input(
        "Backend URL",
        value=st.session_state.backend_url,
        help="Base URL of the FastAPI server that exposes POST /chat",
    )
    st.session_state.backend_url = url_input.rstrip("/")

    st.divider()
    st.subheader("🔑 Session")
    st.code(st.session_state.thread_id[:18] + "...", language=None)
    st.caption("Each session has a unique thread ID for conversation memory.")

    if st.button("🔄 New Session", use_container_width=True,
                 help="Resets conversation memory on the backend"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Actions")
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        """
        <div class="small-muted">
        Expected request body:
        <pre>{"query": "...",\n "thread_id": "..."}</pre>
        Streaming response: SSE / text/event-stream
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask the coder agent to build, debug, or explain code...")

if prompt:
    # 1. Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Stream assistant response
    with st.chat_message("assistant"):
        # Two placeholders stacked: status on top, response below
        status_box = st.empty()   # shows which pipeline node is running
        reply_box  = st.empty()   # streams tokens / shows final reply

        token_buffer = ""
        final_reply  = ""

        try:
            for event in stream_from_backend(prompt):
                t = event.get("type")

                if t == "status":
                    # Update the status pill while the pipeline runs
                    status_box.info(event["message"])

                elif t == "token":
                    # Append each token and re-render with a blinking cursor
                    token_buffer += event["content"]
                    reply_box.markdown(token_buffer + "▌")

                elif t == "final":
                    # Pipeline complete — clear status, show polished reply
                    final_reply = event["reply"]
                    status_box.empty()
                    reply_box.markdown(final_reply)

                elif t == "error":
                    status_box.empty()
                    reply_box.error(f"❌ {event['message']}")
                    final_reply = f"Error: {event['message']}"

            # Edge case: tokens arrived but no "final" event was sent
            if token_buffer and not final_reply:
                final_reply = token_buffer
                status_box.empty()
                reply_box.markdown(final_reply)

        except requests.exceptions.ConnectionError:
            final_reply = "❌ Could not connect to the backend. Is your FastAPI server running and the URL in the sidebar correct?"
            status_box.empty()
            reply_box.error(final_reply)

        except requests.exceptions.Timeout:
            final_reply = "❌ The backend timed out while generating a response."
            status_box.empty()
            reply_box.error(final_reply)

        except requests.exceptions.HTTPError as e:
            final_reply = f"❌ Backend returned an HTTP error: {e}"
            status_box.empty()
            reply_box.error(final_reply)

        except Exception as e:
            final_reply = f"❌ Unexpected error: {e}"
            status_box.empty()
            reply_box.error(final_reply)

    # 3. Persist to chat history
    st.session_state.messages.append({"role": "assistant", "content": final_reply})

    with st.expander("Show raw latest exchange"):
        st.json(
            {
                "user":        prompt,
                "assistant":   final_reply,
                "backend_url": st.session_state.backend_url,
                "thread_id":   st.session_state.thread_id,
            }
        )