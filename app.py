"""
app.py
Streamlit frontend to call FastAPI /predict and display results.
"""
import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Fake News Detector", page_icon="🛡️", layout="wide")

st.title("🛡️ Fake News Detection")
st.write("Paste news text or a URL and click Analyze. Backend must be running at http://localhost:8000")

input_type = st.radio("Input type", ["Text", "URL"], horizontal=True)

text_input = ""
url_input = ""
if input_type == "Text":
    text_input = st.text_area("Paste full article (title + body)", height=300)
else:
    url_input = st.text_input("Article URL")

if st.button("Analyze"):
    if input_type == "Text" and not text_input.strip():
        st.error("Please paste text.")
    elif input_type == "URL" and not url_input.strip():
        st.error("Please enter a URL.")
    else:
        payload = {"text": text_input} if input_type=="Text" else {"url": url_input}
        try:
            with st.spinner("Analyzing..."):
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                label = data.get("label")
                conf = data.get("confidence")
                reason = data.get("reason")
                if label == "Real":
                    st.success(f"✅ Real News — Confidence: {conf}%")
                else:
                    st.error(f"❌ Fake News — Confidence: {conf}%")
                st.markdown("**Reasoning:**")
                st.write(reason)
            else:
                st.error(f"API error: {resp.status_code} {resp.text}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to backend. Start it with: uvicorn main:app --reload --port 8000")
        except Exception as e:
            st.error(f"Error: {e}")