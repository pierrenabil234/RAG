import base64
import io
import ipaddress
import re
import socket
import threading
from pathlib import Path
from urllib.parse import urljoin, urlparse

import gradio as gr
import requests
from PIL import Image
from langchain_classic import LlamaCpp, PromptTemplate
from langchain_classic.document_loaders import DirectoryLoader, TextLoader
from langchain_classic.embeddings.huggingface import HuggingFaceBgeEmbeddings
from langchain_classic.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_community.document_loaders import PyPDFLoader
except ImportError:
    from langchain_classic.document_loaders import PyPDFLoader

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None


MODEL_PATH = "" # used Phi-3-mini-4k-instruct-fp16.gguf
EMBED_MODEL = "thenlper/gte-small"

DATA_PATH = ""

INDEX_DIR = Path("faiss_index")
SUPPORTED = {".md", ".txt", ".pdf"}
TOP_K = 3
MAX_TURNS = 4

IMAGE_COUNT = 3
MAX_IMG_BYTES = 5_000_000
MAX_IMG_SIDE = 640
IMG_TIMEOUT = 8


print("Loading embedding model...")
embed_model = HuggingFaceBgeEmbeddings(model_name=EMBED_MODEL)

print("Loading LLM...")
llm = LlamaCpp(
    model_path=MODEL_PATH,
    n_gpu_layers=-1,
    max_tokens=500,
    n_ctx=4096,
    seed=42,
    verbose=False,
    temperature=0.1,
    stop=["<|end|>", "<|user|>"],
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=80, length_function=len, is_separator_regex=False
)


db = None
db_lock = threading.Lock()


def build_initial_index():
    if INDEX_DIR.exists():
        print(f"Loading saved index from {INDEX_DIR}/ ...")
        return FAISS.load_local(
            str(INDEX_DIR), embed_model, allow_dangerous_deserialization=True
        )

    if DATA_PATH and Path(DATA_PATH).exists():
        print(f"Building index from {DATA_PATH} ...")
        docs = DirectoryLoader(
            path=str(DATA_PATH),
            glob="*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ).load()
        if docs:
            chunks = splitter.split_documents(docs)
            store = FAISS.from_documents(chunks, embed_model)
            store.save_local(str(INDEX_DIR))
            print(f"Indexed {len(docs)} files -> {len(chunks)} chunks.")
            return store

    print("No documents yet - add some in the Documents tab.")
    return None


db = build_initial_index()


def indexed_names():
    if db is None:
        return {}
    counts = {}
    for d in db.docstore._dict.values():
        name = Path(d.metadata.get("source", "unknown")).name
        counts[name] = counts.get(name, 0) + 1
    return counts


def list_sources() -> str:
    counts = indexed_names()
    if not counts:
        return "_No documents indexed yet._"
    lines = [f"- **{name}** ({n} chunks)" for name, n in sorted(counts.items())]
    return f"### Indexed documents ({len(counts)})\n" + "\n".join(lines)


def add_files(files):
    global db
    if not files:
        return "⚠️ Select at least one file first.", list_sources(), None

    added, skipped = [], []
    with db_lock:
        existing = set(indexed_names())
        for f in files:
            path = Path(f if isinstance(f, str) else f.name)
            if path.suffix.lower() not in SUPPORTED:
                skipped.append(f"{path.name} (unsupported type)")
                continue
            if path.name in existing:
                skipped.append(f"{path.name} (already indexed)")
                continue
            try:
                if path.suffix.lower() == ".pdf":
                    docs = PyPDFLoader(str(path)).load()
                else:
                    docs = TextLoader(str(path), encoding="utf-8").load()
                for d in docs:
                    d.metadata["source"] = path.name
                chunks = splitter.split_documents(docs)
                if not chunks:
                    skipped.append(f"{path.name} (no text found)")
                    continue
                if db is None:
                    db = FAISS.from_documents(chunks, embed_model)
                else:
                    db.add_documents(chunks)
                existing.add(path.name)
                added.append(f"{path.name} ({len(chunks)} chunks)")
            except Exception as e:
                skipped.append(f"{path.name} (error: {e})")

        if added:
            db.save_local(str(INDEX_DIR))

    msg = []
    if added:
        msg.append("✅ **Added:** " + ", ".join(added))
    if skipped:
        msg.append("⚠️ **Skipped:** " + ", ".join(skipped))
    return "\n\n".join(msg), list_sources(), None


condense_prompt = PromptTemplate(
    input_variables=["history", "question"],
    template="""<|user|>
Given the conversation below and a follow-up question, rewrite the follow-up
as a single standalone question that makes sense without the conversation.
If it is already standalone, repeat it unchanged. Output only the question.

Conversation:
{history}

Follow-up question: {question}<|end|>
<|assistant|>""",
)

answer_prompt = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""<|user|>
You are a helpful assistant discussing the user's documents with them.
Answer using the relevant information below and the conversation so far.
If the information doesn't contain the answer, say so instead of guessing.

Relevant information:
{context}

Conversation so far:
{history}

Question: {question}<|end|>
<|assistant|>""",
)


HEADERS = {"User-Agent": "RAGTutor/1.0 (personal local project)"}
ALLOWED_IMG_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}

IMAGE_TRIGGER = re.compile(
    r"\b(image|images|picture|pictures|photo|photos|diagram|diagrams|illustration|"
    r"illustrations|visual|visuals|visuali[sz]e|visuali[sz]ation|sketch|draw|drawing|"
    r"infographic|flowchart)\b",
    re.IGNORECASE,
)

image_query_prompt = PromptTemplate(
    input_variables=["question"],
    template="""<|user|>
Write a short web image search query (2 to 6 words) for the topic of this request.
Include a word like "diagram" or "illustration" when it helps. Output only the query.

Request: {question}<|end|>
<|assistant|>""",
)


def wants_image(message: str) -> bool:
    return bool(IMAGE_TRIGGER.search(message))


def make_image_query(standalone: str) -> str:
    try:
        raw = llm.invoke(image_query_prompt.format(question=standalone)).strip()
        q = raw.splitlines()[0] if raw else ""
    except Exception:
        q = ""
    q = re.sub(r"[^\w\s]", " ", q or standalone)
    return " ".join(q.split()[:8]) or "diagram"


def is_safe_url(url: str) -> bool:
    try:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        for info in socket.getaddrinfo(p.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if (ip.is_private or ip.is_loopback or ip.is_link_local
                    or ip.is_reserved or ip.is_multicast):
                return False
        return True
    except Exception:
        return False


def download_image(url: str):
    for _ in range(4):
        if not is_safe_url(url):
            return None
        r = requests.get(url, headers=HEADERS, timeout=IMG_TIMEOUT,
                         stream=True, allow_redirects=False)
        if r.status_code in (301, 302, 303, 307, 308):
            url = urljoin(url, r.headers.get("Location", ""))
            r.close()
            continue
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype not in ALLOWED_IMG_TYPES:
            r.close()
            return None
        data = bytearray()
        for chunk in r.iter_content(65536):
            data.extend(chunk)
            if len(data) > MAX_IMG_BYTES:
                r.close()
                return None
        return bytes(data)
    return None


def to_data_uri(data: bytes) -> str:
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    img.thumbnail((MAX_IMG_SIDE, MAX_IMG_SIDE))

    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    mime = "image/png"
    if buf.tell() > 200_000:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def search_wikimedia(query: str, n: int):
    try:
        params = {
            "action": "query", "format": "json",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap|drawing",
            "gsrnamespace": 6, "gsrlimit": n * 3,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size",
            "iiurlwidth": MAX_IMG_SIDE,
        }
        r = requests.get("https://commons.wikimedia.org/w/api.php",
                         params=params, headers=HEADERS, timeout=IMG_TIMEOUT)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
    except Exception:
        return []

    def clean(html):
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()

    results = []
    for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        info = (p.get("imageinfo") or [None])[0]
        if not info or info.get("width", 0) < 200:
            continue
        meta = info.get("extmetadata", {})
        title = re.sub(r"\.\w+$", "", p.get("title", "").removeprefix("File:"))
        desc = clean(meta.get("ImageDescription", {}).get("value"))
        results.append({
            "title": (desc or title)[:100],
            "urls": [u for u in (info.get("thumburl"), info.get("url")) if u],
            "page_url": info.get("descriptionurl", ""),
            "source": "Wikimedia Commons",
            "license": clean(meta.get("LicenseShortName", {}).get("value")),
        })
    return results


def search_ddg(query: str, n: int):
    if DDGS is None:
        return []
    try:
        with DDGS() as d:
            hits = list(d.images(query, safesearch="on", max_results=n * 3))
    except Exception:
        return []
    results = []
    for h in hits:
        page = h.get("url", "")
        results.append({
            "title": h.get("title", ""),
            "urls": [u for u in (h.get("image"), h.get("thumbnail")) if u],
            "page_url": page,
            "source": urlparse(page).hostname or "web",
            "license": "",
        })
    return results


def get_images(query: str, n: int = IMAGE_COUNT):
    results, seen = [], set()
    for search in (search_wikimedia, search_ddg):
        if len(results) >= n:
            break
        for cand in search(query, n):
            if len(results) >= n:
                break
            for url in cand["urls"]:
                if url in seen:
                    continue
                seen.add(url)
                try:
                    data = download_image(url)
                    if data:
                        cand["data_uri"] = to_data_uri(data)
                        results.append(cand)
                        break
                except Exception:
                    continue
    return results


def md_clean(text, limit=100) -> str:
    text = re.sub(r"[\[\]()<>*_`|#!\\]", "", text or "")
    return re.sub(r"\s+", " ", text).strip()[:limit]


def md_url(url) -> str:
    if urlparse(url or "").scheme not in ("http", "https"):
        return ""
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def render_images(images, query: str) -> str:
    if not images:
        return f"*I couldn't find usable images for “{md_clean(query)}”.*"
    blocks = [f"**🖼️ Images for “{md_clean(query)}”**"]
    for im in images:
        title = md_clean(im["title"]) or "image"
        link = md_url(im["page_url"])
        source = md_clean(im["source"], 40)
        src = f"[{source}]({link})" if link else source
        lic = f" · {md_clean(im['license'], 40)}" if im.get("license") else ""
        blocks.append(f"![{title}]({im['data_uri']})\n\n*{title}* — {src}{lic}")
    return "\n\n".join(blocks)


SOURCE_MARK = "\n\n---\n"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


def to_pairs(history):
    pairs, pending = [], None
    for m in history:
        if isinstance(m, dict):
            role, content = m["role"], _text(m["content"])
            if role == "user":
                pending = content
            elif role == "assistant" and pending is not None:
                pairs.append((pending, content.split(SOURCE_MARK)[0]))
                pending = None
        else:
            u, a = m
            if u is not None and a is not None:
                pairs.append((_text(u), _text(a).split(SOURCE_MARK)[0]))
    return pairs


def format_history(pairs, max_turns=MAX_TURNS):
    recent = pairs[-max_turns:]
    if not recent:
        return "(no previous messages)"
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in recent)


def chat_fn(message, history, use_web_images=True):
    if db is None:
        yield "I don't have any documents yet. Add some in the **Documents** tab first."
        return

    pairs = to_pairs(history)
    hist = format_history(pairs)

    if pairs:
        standalone = llm.invoke(
            condense_prompt.format(history=hist, question=message)
        ).strip()
    else:
        standalone = message

    with db_lock:
        docs = db.as_retriever(search_kwargs={"k": TOP_K}).invoke(standalone)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = answer_prompt.format(context=context, history=hist, question=message)
    partial = ""
    for token in llm.stream(prompt):
        partial += token
        yield partial

    answer = partial.strip()
    images_md, memory_note = "", ""
    if wants_image(message):
        if use_web_images:
            yield answer + "\n\n*🔎 Looking for images...*"
            img_query = make_image_query(standalone)
            images = get_images(img_query)
            images_md = render_images(images, img_query)
            if images:
                memory_note = (
                    f"\n\n<!-- [Assistant also showed {len(images)} web images "
                    f"for: {img_query}] -->"
                )
        else:
            images_md = "*Image search is turned off (tick the 🌐 checkbox above the chat to enable it).*"

    sources = sorted({Path(d.metadata.get("source", "unknown")).name for d in docs})
    footer = f"*Searched for: {standalone}*\n\n*Sources: {', '.join(sources)}*"
    if images_md:
        footer += "\n\n" + images_md
    yield answer + memory_note + SOURCE_MARK + footer


def build_ui():
    with gr.Blocks(title="RAG Chat") as demo:
        gr.Markdown("# 📚 Chat with your documents")

        with gr.Tabs():
            with gr.Tab("💬 Chat"):
                web_toggle = gr.Checkbox(
                    value=True,
                    label="🌐 Fetch web images when I ask for a picture or diagram "
                          "(sends the search query to Wikimedia / DuckDuckGo)",
                )
                gr.ChatInterface(fn=chat_fn, additional_inputs=[web_toggle])

            with gr.Tab("📁 Documents"):
                gr.Markdown(
                    "Upload `.md`, `.txt` or `.pdf` files. They're chunked, embedded "
                    "and added to the index right away."
                )
                files = gr.File(
                    label="Files",
                    file_count="multiple",
                    file_types=[".md", ".txt", ".pdf"],
                )
                add_btn = gr.Button("Add to knowledge base", variant="primary")
                status = gr.Markdown()
                indexed = gr.Markdown()

                add_btn.click(add_files, inputs=files, outputs=[status, indexed, files])

        demo.load(list_sources, None, indexed)
    return demo


if __name__ == "__main__":
    build_ui().launch()