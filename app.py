import streamlit as st
from transcript import get_transcript
from embeddings import process_and_store, retrieve_relevant_chunks
from qa_chain import get_answer

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Q&A",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 YouTube Video Q&A")
st.caption("Ask anything about a YouTube video using its transcript.")

# ── Session state init ────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "collection" not in st.session_state:
    st.session_state.collection = None

if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False

if "current_url" not in st.session_state:
    st.session_state.current_url = ""

# ── Video loader ──────────────────────────────────────────────
with st.container():
    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed"
    )
    load_btn = st.button("🚀 Load Video", use_container_width=True)

if load_btn and url_input:
    if url_input == st.session_state.current_url and st.session_state.video_loaded:
        st.info("This video is already loaded!")
    else:
        with st.spinner("Fetching transcript..."):
            result = get_transcript(url_input)

        if not result["success"]:
            st.error(result["error"])
        else:
            with st.spinner("Chunking and embedding transcript..."):
                collection = process_and_store(result["segments"])

            st.session_state.collection = collection
            st.session_state.video_loaded = True
            st.session_state.current_url = url_input
            st.session_state.chat_history = []  # Reset chat for new video

            seg_count = len(result["segments"])
            st.success(f"✅ Video loaded! Extracted {seg_count} transcript segments.")

            # Show embedded video
            st.video(url_input)

elif load_btn and not url_input:
    st.warning("Please enter a YouTube URL first.")

st.divider()

# ── Chat interface ────────────────────────────────────────────
if st.session_state.video_loaded:
    # Render existing chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "timestamps" in msg:
                with st.expander("📍 Source timestamps"):
                    for ts in msg["timestamps"]:
                        st.markdown(f"- `{ts}`")

    # Chat input
    user_input = st.chat_input("Ask something about the video...")

    if user_input:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Retrieve + answer
        with st.spinner("Thinking..."):
            chunks = retrieve_relevant_chunks(user_input, st.session_state.collection)
            answer = get_answer(chunks, user_input)
            timestamps = list(dict.fromkeys([c["timestamp"] for c in chunks]))  # deduplicated

        # Show assistant message
        with st.chat_message("assistant"):
            st.markdown(answer)
            with st.expander("📍 Source timestamps"):
                for ts in timestamps:
                    st.markdown(f"- `{ts}`")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "timestamps": timestamps
        })

else:
    st.info("👆 Paste a YouTube URL above and click **Load Video** to get started.")