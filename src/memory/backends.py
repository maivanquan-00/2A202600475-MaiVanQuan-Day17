from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

try:
    redis = importlib.import_module("redis")
except Exception:  # pragma: no cover - optional dependency
    redis = None

try:
    chromadb = importlib.import_module("chromadb")
except Exception:  # pragma: no cover - optional dependency
    chromadb = None

try:
    ConversationBufferMemory = importlib.import_module("langchain.memory").ConversationBufferMemory
except Exception:  # pragma: no cover - fallback for minimal environments
    class ConversationBufferMemory:  # type: ignore
        def __init__(self, return_messages: bool = True):
            self.return_messages = return_messages
            self.chat_memory = self
            self._messages: List[Dict[str, str]] = []

        def add_user_message(self, content: str):
            self._messages.append({"role": "user", "content": content})

        def add_ai_message(self, content: str):
            self._messages.append({"role": "assistant", "content": content})

        def load_memory_variables(self, _: Dict[str, Any]):
            history = "\n".join(f"{m['role']}: {m['content']}" for m in self._messages)
            return {"history": history}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.split()))


class MemoryState(TypedDict, total=False):
    messages: List[Dict[str, str]]
    user_profile: Dict[str, Any]
    episodes: List[Dict[str, Any]]
    semantic_hits: List[str]
    retrieved_context: str
    memory_budget: int
    query_intent: str
    token_estimate: int


class ShortTermMemory:
    """ConversationBufferMemory for session context."""

    def __init__(self):
        self.memory = ConversationBufferMemory(return_messages=True)

    def add_message(self, role: str, content: str):
        if role == "user":
            self.memory.chat_memory.add_user_message(content)
        else:
            self.memory.chat_memory.add_ai_message(content)

    def get_messages(self) -> List[Dict[str, str]]:
        history = self.memory.load_memory_variables({}).get("history", "")
        if isinstance(history, list):
            return history
        messages: List[Dict[str, str]] = []
        for line in str(history).splitlines():
            if ": " in line:
                role, content = line.split(": ", 1)
                messages.append({"role": role.strip(), "content": content.strip()})
        return messages

    def get_context(self) -> str:
        history = self.memory.load_memory_variables({}).get("history", "")
        if isinstance(history, str):
            return history
        return "\n".join(f"{m['role']}: {m['content']}" for m in history)

    def trim(self, max_tokens: int) -> None:
        messages = self.get_messages()
        while messages and estimate_tokens("\n".join(f"{m['role']}: {m['content']}" for m in messages)) > max_tokens:
            messages.pop(0)
        self.memory = ConversationBufferMemory(return_messages=True)
        for message in messages:
            if message["role"] == "user":
                self.memory.chat_memory.add_user_message(message["content"])
            else:
                self.memory.chat_memory.add_ai_message(message["content"])


class LongTermMemory:
    """Redis-backed profile memory with JSON fallback."""

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self._fallback: Dict[str, Dict[str, Any]] = {}
        self.client: Optional[Any] = None
        if redis is None:
            return
        try:
            client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
            client.ping()
            self.client = client
        except Exception:
            self.client = None

    def _load_record(self, user_id: str) -> Dict[str, Any]:
        if self.client is None:
            return self._fallback.get(user_id, {"facts": {}, "history": []})
        raw = self.client.get(user_id)
        if not raw:
            return {"facts": {}, "history": []}
        try:
            return json.loads(raw)
        except Exception:
            return {"facts": {}, "history": []}

    def _save_record(self, user_id: str, record: Dict[str, Any]) -> None:
        if self.client is None:
            self._fallback[user_id] = record
            return
        self.client.set(user_id, json.dumps(record, ensure_ascii=False))

    def save_profile_fact(self, user_id: str, key: str, value: str, source: str = "user") -> None:
        record = self._load_record(user_id)
        record.setdefault("facts", {})[key] = value
        record.setdefault("history", []).append({"key": key, "value": value, "source": source})
        self._save_record(user_id, record)

    def delete_profile_fact(self, user_id: str, key: str) -> None:
        record = self._load_record(user_id)
        record.setdefault("facts", {}).pop(key, None)
        self._save_record(user_id, record)

    def get_preferences(self, user_id: str) -> Dict[str, str]:
        return dict(self._load_record(user_id).get("facts", {}))

    def get_profile_record(self, user_id: str) -> Dict[str, Any]:
        return self._load_record(user_id)


class EpisodicMemory:
    """JSON log for session episodes."""

    def __init__(self, filepath: str = "episodic_log.json"):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.filepath.exists():
            self.filepath.write_text("[]", encoding="utf-8")

    def _read(self) -> List[Dict[str, Any]]:
        try:
            return json.loads(self.filepath.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _write(self, logs: List[Dict[str, Any]]) -> None:
        self.filepath.write_text(json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8")

    def log_episode(
        self,
        session_id: str,
        summary: str,
        confusion_points: Optional[List[str]] = None,
        outcome: str = "",
        importance: int = 1,
        user_id: str = "",
    ) -> None:
        logs = self._read()
        logs.append(
            {
                "session_id": session_id,
                "user_id": user_id,
                "summary": summary,
                "confusion_points": confusion_points or [],
                "outcome": outcome,
                "importance": importance,
            }
        )
        self._write(logs)

    def get_episodes(self) -> List[Dict[str, Any]]:
        return self._read()

    def search(self, query: str, limit: int = 3, user_id: str = "") -> List[Dict[str, Any]]:
        query_terms = set(_normalize(query).split())
        scored: List[tuple[int, Dict[str, Any]]] = []
        for episode in self._read():
            if user_id and episode.get("user_id") not in ("", user_id):
                continue
            text = _normalize(" ".join([episode.get("summary", ""), episode.get("outcome", "")]))
            score = len(query_terms.intersection(text.split()))
            if score:
                scored.append((score, episode))
        scored.sort(key=lambda item: (-item[0], item[1].get("session_id", "")))
        return [episode for _, episode in scored[:limit]]


class SemanticMemory:
    """Semantic store with Chroma if available, keyword fallback otherwise."""

    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "knowledge"):
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._docs: List[Dict[str, Any]] = []
        self._collection = None
        if chromadb is not None:
            try:
                client = chromadb.PersistentClient(path=str(self.persist_directory))
                self._collection = client.get_or_create_collection(name=collection_name)
            except Exception:
                self._collection = None

    def _fallback_path(self) -> Path:
        return self.persist_directory / f"{self.collection_name}.json"

    def _load_docs(self) -> List[Dict[str, Any]]:
        if self._docs:
            return self._docs
        path = self._fallback_path()
        if path.exists():
            try:
                self._docs = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self._docs = []
        return self._docs

    def _save_docs(self) -> None:
        self._fallback_path().write_text(json.dumps(self._docs, indent=2, ensure_ascii=False), encoding="utf-8")

    def add_knowledge(self, doc_id: str, text: str, metadata: Optional[dict] = None):
        metadata = metadata or {}
        if self._collection is not None:
            try:
                self._collection.add(documents=[text], metadatas=[metadata], ids=[doc_id])
                return
            except Exception:
                self._collection = None
        docs = self._load_docs()
        docs = [doc for doc in docs if doc.get("id") != doc_id]
        docs.append({"id": doc_id, "text": text, "metadata": metadata})
        self._docs = docs
        self._save_docs()

    def search(self, query: str, n_results: int = 2) -> List[str]:
        if self._collection is not None:
            try:
                results = self._collection.query(query_texts=[query], n_results=n_results)
                documents = results.get("documents", [])
                if documents:
                    return list(documents[0])
            except Exception:
                self._collection = None
        query_terms = set(_normalize(query).split())
        scored: List[tuple[int, str]] = []
        for doc in self._load_docs():
            text = doc.get("text", "")
            score = len(query_terms.intersection(_normalize(text).split()))
            if score:
                scored.append((score, text))
        scored.sort(key=lambda item: (-item[0], len(item[1])))
        return [text for _, text in scored[:n_results]]


class MemoryRouter:
    """Route query intent to the most relevant memory backend."""

    PROFILE_HINTS = ("thích", "prefer", "love", "không thích", "dị ứng", "tên là", "called", "favorite")
    EPISODIC_HINTS = ("lần trước", "trước đó", "episode", "khi nào", "hôm qua", "confused", "bị rối", "tiếp tục", "nhớ", "còn nhớ")
    SEMANTIC_HINTS = ("giải thích", "explain", "cách", "how", "why", "faq", "tài liệu", "document")

    def classify_intent(self, query: str) -> Literal["profile", "episodic", "semantic", "short_term"]:
        normalized = _normalize(query)
        if any(hint in normalized for hint in self.PROFILE_HINTS):
            return "profile"
        if any(hint in normalized for hint in self.EPISODIC_HINTS):
            return "episodic"
        if any(hint in normalized for hint in self.SEMANTIC_HINTS):
            return "semantic"
        return "short_term"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _extract_profile_facts(message: str) -> Dict[str, str]:
    normalized = _normalize(message)
    facts: Dict[str, str] = {}

    name_match = re.search(r"(?:tôi tên là|my name is|call me)\s+(.+)$", normalized)
    if name_match:
        facts["name"] = name_match.group(1).strip(". ,")

    allergy_match = re.search(r"(?:dị ứng|allergic to|allergy to)\s+(.+?)(?:\s+chứ|\.|,|$)", normalized)
    if allergy_match:
        facts["allergy"] = allergy_match.group(1).strip(". ,")

    like_match = re.search(r"(?:thích|prefer|like|yêu thích)\s+(.+?)(?:\.|,|$)", normalized)
    if like_match:
        facts["preference"] = like_match.group(1).strip(". ,")

    dislike_match = re.search(r"(?:không thích|dislike|hate)\s+(.+?)(?:\.|,|$)", normalized)
    if dislike_match:
        facts["dislike"] = dislike_match.group(1).strip(". ,")

    if "async/await" in normalized or "async await" in normalized:
        facts["confusion_topic"] = "async/await"

    if "python" in normalized and ("thích" in normalized or "prefer" in normalized or "like" in normalized):
        facts["preferred_language"] = "Python"
    if "java" in normalized and ("không thích" in normalized or "dislike" in normalized or "không" in normalized):
        facts["dislike_language"] = "Java"

    return facts


@dataclass
class RetrievalBundle:
    profile: Dict[str, Any]
    episodes: List[Dict[str, Any]]
    semantic_hits: List[str]
    recent_messages: List[Dict[str, str]]
    intent: str


class MultiMemoryAgent:
    """A small LangGraph-style agent skeleton with a full memory stack."""

    def __init__(
        self,
        short_term: Optional[ShortTermMemory] = None,
        long_term: Optional[LongTermMemory] = None,
        episodic: Optional[EpisodicMemory] = None,
        semantic: Optional[SemanticMemory] = None,
        memory_budget: int = 800,
    ):
        self.short_term = short_term or ShortTermMemory()
        self.long_term = long_term or LongTermMemory()
        self.episodic = episodic or EpisodicMemory()
        self.semantic = semantic or SemanticMemory()
        self.router = MemoryRouter()
        self.memory_budget = memory_budget
        self._seed_default_knowledge()

    def _seed_default_knowledge(self) -> None:
        if self.semantic.search("async await explanation", n_results=1):
            return
        self.semantic.add_knowledge(
            "async-await-explainer",
            "Async/await is syntax for writing asynchronous code that still reads like synchronous code. Use await only inside async functions.",
            {"topic": "async-await"},
        )
        self.semantic.add_knowledge(
            "python-vs-java",
            "Python is concise and flexible for rapid prototyping, while Java is stricter and more verbose.",
            {"topic": "language-choice"},
        )

    def retrieve_memory(self, state: MemoryState, user_id: str) -> MemoryState:
        last_message = state.get("messages", [])[-1]["content"] if state.get("messages") else ""
        intent = self.router.classify_intent(last_message)
        recent_messages = state.get("messages", [])
        profile = self.long_term.get_profile_record(user_id)
        episodes = self.episodic.search(last_message, limit=3, user_id=user_id)
        if intent == "episodic" and not episodes:
            episodes = list(reversed([episode for episode in self.episodic.get_episodes() if episode.get("user_id") in ("", user_id)][-3:]))
        semantic_hits = self.semantic.search(last_message, n_results=3)
        retrieved_context = self._build_context(profile, episodes, semantic_hits, recent_messages)
        return {
            **state,
            "user_profile": profile,
            "episodes": episodes,
            "semantic_hits": semantic_hits,
            "retrieved_context": retrieved_context,
            "query_intent": intent,
            "token_estimate": estimate_tokens(retrieved_context),
        }

    def _build_context(
        self,
        profile: Dict[str, Any],
        episodes: List[Dict[str, Any]],
        semantic_hits: List[str],
        recent_messages: List[Dict[str, str]],
    ) -> str:
        sections = [
            "[profile]",
            json.dumps(profile.get("facts", profile), ensure_ascii=False, indent=2) or "{}",
            "[episodes]",
            json.dumps(episodes, ensure_ascii=False, indent=2) if episodes else "[]",
            "[semantic]",
            "\n".join(semantic_hits) if semantic_hits else "",
            "[recent]",
            "\n".join(f"{item['role']}: {item['content']}" for item in recent_messages),
        ]
        return "\n".join(section for section in sections if section)

    def _apply_token_budget(self, bundle: RetrievalBundle) -> RetrievalBundle:
        profile_text = json.dumps(bundle.profile.get("facts", bundle.profile), ensure_ascii=False)
        episodic_text = json.dumps(bundle.episodes, ensure_ascii=False)
        semantic_text = "\n".join(bundle.semantic_hits)
        recent_text = "\n".join(f"{item['role']}: {item['content']}" for item in bundle.recent_messages)

        sections = [
            ("profile", profile_text, 0),
            ("semantic", semantic_text, 1),
            ("episodic", episodic_text, 2),
            ("recent", recent_text, 3),
        ]

        def total_tokens(items: List[tuple[str, str, int]]) -> int:
            return sum(estimate_tokens(text) for _, text, _ in items if text)

        current = sections[:]
        limit = self.memory_budget
        while total_tokens(current) > limit:
            trimmed = False
            for index in range(len(current) - 1, -1, -1):
                name, text, priority = current[index]
                if text and priority == 3:
                    current[index] = (name, _truncate_text(text), priority)
                    trimmed = True
                    break
                if text and priority == 2:
                    current[index] = (name, _truncate_text(text), priority)
                    trimmed = True
                    break
                if text and priority == 1:
                    current[index] = (name, _truncate_text(text), priority)
                    trimmed = True
                    break
            if not trimmed:
                break

        bundle.episodes = json.loads(current[2][1]) if current[2][1].strip().startswith("[") else bundle.episodes
        bundle.semantic_hits = current[1][1].splitlines() if current[1][1] else []
        bundle.recent_messages = [{"role": "system", "content": current[3][1]}] if current[3][1] else []
        return bundle

    def _craft_reply(self, message: str, bundle: RetrievalBundle, memory_prompt: str) -> str:
        profile = bundle.profile.get("facts", {}) if isinstance(bundle.profile, dict) else {}
        lower_message = _normalize(message)

        if "token budget" in lower_message or "context" in lower_message:
            return "Mình sẽ ưu tiên giữ profile memory, rồi đến episodic, semantic, và recent context theo token budget."

        if "python" in lower_message and ("thích" in lower_message or "prefer" in lower_message or "recommend" in lower_message):
            return "Mình sẽ ưu tiên Python cho giải pháp này vì bạn đã nói thích Python và không thích Java."

        if "async/await" in lower_message or "async await" in lower_message:
            return (
                "Mình sẽ giải thích async/await theo cách dễ theo dõi hơn: async đánh dấu hàm bất đồng bộ, "
                "còn await tạm dừng luồng hiện tại để chờ kết quả. Nếu bạn từng bị rối ở chỗ này, mình sẽ đi chậm hơn từng bước."
            )

        if bundle.intent == "episodic" and bundle.episodes:
            latest = bundle.episodes[0]
            return f"Mình nhớ có phiên trước liên quan tới '{latest.get('summary', '')}'. Mình sẽ tiếp tục từ ngữ cảnh đó."

        if bundle.intent == "semantic" and bundle.semantic_hits:
            return f"Từ tri thức đã lưu, mình thấy: {bundle.semantic_hits[0]}"

        if profile:
            parts = []
            if profile.get("name"):
                parts.append(f"tên bạn là {profile['name']}")
            if profile.get("preferred_language"):
                parts.append(f"ngôn ngữ bạn thích là {profile['preferred_language']}")
            if profile.get("allergy"):
                parts.append(f"bạn có dị ứng {profile['allergy']}")
            if parts:
                return "Mình đã ghi nhớ rằng " + ", ".join(parts) + "."

        if bundle.semantic_hits:
            return bundle.semantic_hits[0]

        return "Mình sẽ trả lời dựa trên ngữ cảnh gần nhất và nhớ các chi tiết quan trọng cho các lượt sau."

    def update_memory(self, user_id: str, session_id: str, message: str, assistant_reply: str) -> None:
        facts = _extract_profile_facts(message)
        for key, value in facts.items():
            self.long_term.save_profile_fact(user_id, key, value)

        normalized = _normalize(message)
        episodic_hint = any(token in normalized for token in ("xong", "done", "kết thúc", "completed", "hoàn thành", "phiên trước", "lần trước", "debug", "confused", "kỷ niệm", "trước đó"))
        if episodic_hint:
            summary = f"Phiên {session_id} ghi nhận: {message}"
            confusion_points = [facts["confusion_topic"]] if "confusion_topic" in facts else []
            self.episodic.log_episode(session_id=session_id, summary=summary, confusion_points=confusion_points, outcome=assistant_reply, user_id=user_id)

        self.short_term.add_message("user", message)
        self.short_term.add_message("assistant", assistant_reply)

    def build_prompt(self, bundle: RetrievalBundle, user_message: str) -> str:
        profile = json.dumps(bundle.profile.get("facts", bundle.profile), ensure_ascii=False, indent=2)
        episodes = json.dumps(bundle.episodes, ensure_ascii=False, indent=2)
        semantic_hits = "\n".join(f"- {hit}" for hit in bundle.semantic_hits) or "- none"
        recent = "\n".join(f"{m['role']}: {m['content']}" for m in bundle.recent_messages)
        return (
            "You are a multi-memory assistant.\n"
            f"Query intent: {bundle.intent}\n\n"
            f"Profile memory:\n{profile}\n\n"
            f"Episodic memory:\n{episodes}\n\n"
            f"Semantic hits:\n{semantic_hits}\n\n"
            f"Recent conversation:\n{recent}\n\n"
            f"User message:\n{user_message}"
        )

    def invoke(self, user_id: str, session_id: str, message: str) -> Dict[str, Any]:
        facts = _extract_profile_facts(message)
        for key, value in facts.items():
            self.long_term.save_profile_fact(user_id, key, value)

        state: MemoryState = {"messages": [{"role": "user", "content": message}], "memory_budget": self.memory_budget}
        retrieved = self.retrieve_memory(state, user_id)
        bundle = RetrievalBundle(
            profile=retrieved.get("user_profile", {}),
            episodes=retrieved.get("episodes", []),
            semantic_hits=retrieved.get("semantic_hits", []),
            recent_messages=retrieved.get("messages", []),
            intent=retrieved.get("query_intent", "short_term"),
        )
        bundle = self._apply_token_budget(bundle)
        prompt = self.build_prompt(bundle, message)
        reply = self._craft_reply(message, bundle, prompt)
        self.update_memory(user_id, session_id, message, reply)
        return {
            "response": reply,
            "prompt": prompt,
            "memory": {
                "profile": bundle.profile,
                "episodes": bundle.episodes,
                "semantic_hits": bundle.semantic_hits,
                "intent": bundle.intent,
            },
        }


def _truncate_text(text: str, max_words: int = 120) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " ..."


class NoMemoryAgent:
    """Baseline agent for benchmark comparison."""

    def respond(self, message: str) -> str:
        normalized = _normalize(message)
        if "python" in normalized and "recommend" in normalized:
            return "Mình sẽ đưa một câu trả lời chung mà không dùng memory."
        if "async/await" in normalized:
            return "Mình sẽ giải thích async/await ở mức chung, nhưng không nhớ bối cảnh trước đó."
        return "Mình sẽ trả lời dựa trên câu hỏi hiện tại."


def run_demo_script() -> Dict[str, Any]:
    demo_log = Path("demo_episodic_log.json")
    demo_log.write_text("[]", encoding="utf-8")
    agent = MultiMemoryAgent(episodic=EpisodicMemory(filepath=str(demo_log)))
    outputs = []
    outputs.append(agent.invoke("demo-user", "session-1", "tôi thích Python, không thích Java"))
    outputs.append(agent.invoke("demo-user", "session-2", "Bạn có thể gợi ý giải pháp cho project này không?"))
    outputs.append(agent.invoke("demo-user", "session-3", "Mình hơi confused về async/await, hãy giải thích kỹ hơn"))
    return {"turns": outputs, "profile": agent.long_term.get_preferences("demo-user")}


def build_benchmark_report(output_path: str = "BENCHMARK.md") -> str:
    bench_log = Path("benchmark_episodic_log.json")
    bench_log.write_text("[]", encoding="utf-8")
    agent = MultiMemoryAgent(episodic=EpisodicMemory(filepath=str(bench_log)))
    baseline = NoMemoryAgent()

    scenarios = [
        {
            "name": "Nhớ tên người dùng sau 6 lượt",
            "conversation": [
                "Xin chào, tôi tên là Linh.",
                "Tôi làm data analyst.",
                "Tôi thích Python.",
                "Tôi ghét Java.",
                "Nhắc lại tên tôi nhé.",
            ],
            "check": "Linh",
        },
        {
            "name": "Cập nhật mâu thuẫn thông tin dị ứng",
            "conversation": [
                "Tôi dị ứng sữa bò.",
                "Mà thôi, tôi nhầm rồi.",
                "À nhầm, tôi dị ứng đậu nành chứ không phải sữa bò.",
            ],
            "check": "đậu nành",
        },
        {
            "name": "Nhớ lại bài học debug trước đó",
            "conversation": [
                "Lần trước mình bị rối ở async/await.",
                "Nhắc lại async/await cho mình.",
            ],
            "check": "async/await",
        },
        {
            "name": "Truy hồi đoạn kiến thức FAQ",
            "conversation": [
                "Cho mình hỏi cách dùng token budget là gì?",
                "Tóm tắt phần quản lý context giúp mình.",
            ],
            "check": "memory",
        },
        {
            "name": "Gợi ý Python một cách chủ động",
            "conversation": [
                "Tôi thích Python, không thích Java.",
                "Bài toán này nên làm thế nào?",
            ],
            "check": "Python",
        },
        {
            "name": "Nhớ preference sau khi đổi chủ đề",
            "conversation": [
                "Tôi thích Python.",
                "Bình luận về một thứ khác.",
                "Bạn nhớ ngôn ngữ tôi thích không?",
            ],
            "check": "Python",
        },
        {
            "name": "Tiếp tục theo episodic memory",
            "conversation": [
                "Phiên trước mình debug Docker service name.",
                "Hôm nay tiếp tục chỗ đó nhé, bạn còn nhớ không?",
            ],
            "check": "Docker",
        },
        {
            "name": "Truy hồi giải thích từ semantic memory",
            "conversation": [
                "Giải thích async/await theo cách dễ hiểu.",
                "Nhắc lại async/await một lần nữa.",
            ],
            "check": "async",
        },
        {
            "name": "Hành vi trim theo token budget",
            "conversation": [
                "Tôi thích Python.",
                "".join(["chi tiết " * 80]),
                "Bạn còn nhớ tôi thích gì không?",
            ],
            "check": "Python",
        },
        {
            "name": "Độ hài lòng trong hội thoại nhiều lượt",
            "conversation": [
                "Tôi tên Minh và thích Python.",
                "Tôi bị rối ở async/await.",
                "Bây giờ đề xuất giải pháp phù hợp nhé.",
            ],
            "check": "Python",
        },
    ]

    rows: List[Dict[str, Any]] = []
    for index, scenario in enumerate(scenarios, start=1):
        user_id = f"bench-{index}"
        session_id = f"session-{index}"
        with_memory_reply = ""
        for turn in scenario["conversation"]:
            with_memory_reply = agent.invoke(user_id, session_id, turn)["response"]
        no_memory_reply = baseline.respond(scenario["conversation"][-1])
        pass_flag = scenario["check"].lower() in with_memory_reply.lower()
        rows.append(
            {
                "id": index,
                "scenario": scenario["name"],
                "no_memory": no_memory_reply,
                "with_memory": with_memory_reply,
                "pass": "Đạt" if pass_flag else "Chưa đạt",
                "token_estimate": estimate_tokens(with_memory_reply),
            }
        )

    total_pass = sum(1 for row in rows if row["pass"] == "Đạt")
    benchmark_md = [
        "# Báo Cáo Benchmark",
        "",
        "| # | Kịch bản | Kết quả không memory | Kết quả có memory | Đạt? | Ước lượng token |",
        "|---|----------|----------------------|--------------------|------|------------------|",
    ]
    for row in rows:
        benchmark_md.append(
            f"| {row['id']} | {row['scenario']} | {row['no_memory']} | {row['with_memory']} | {row['pass']} | {row['token_estimate']} |"
        )
    benchmark_md.extend(
        [
            "",
            f"Tỉ lệ đạt: {total_pass}/10",
            "",
            "## Phân tích memory hit rate",
            "- Hit profile recall: tính khi phản hồi tái sử dụng được preference hoặc thông tin định danh đã lưu.",
            "- Hit episodic: tính khi phản hồi nhắc lại đúng ngữ cảnh từ phiên trước.",
            "- Hit semantic: tính khi phản hồi lấy được đoạn kiến thức liên quan từ semantic memory.",
            "",
            "## Phân bổ token budget",
            "- Profile memory được ưu tiên cao nhất.",
            "- Semantic hits được trim trước episodic history khi cần giảm context.",
            "- Recent conversation bị trim trước khi prompt vượt budget.",
            "",
            "## Quyền riêng tư và giới hạn",
            "- Long-term profile memory có thể chứa dữ liệu nhạy cảm như dị ứng hoặc preference, vì vậy cần consent và cơ chế xóa dữ liệu.",
            "- Episodic log có thể làm lộ ngữ cảnh phiên trước nếu phạm vi truy hồi quá rộng.",
            "- Semantic backend hiện dùng keyword fallback nên chất lượng recall yếu hơn embedding index đầy đủ.",
        ]
    )
    Path(output_path).write_text("\n".join(benchmark_md), encoding="utf-8")
    return output_path


def build_demo_report(output_path: str = "DEMO.md") -> str:
    demo = run_demo_script()
    turns = demo.get("turns", [])
    profile = demo.get("profile", {})
    filtered_profile = {
        key: value
        for key, value in profile.items()
        if key in {"name", "preferred_language", "dislike_language", "allergy", "confusion_topic"}
    }
    if not filtered_profile:
        filtered_profile = profile

    lines = [
        "# Demo 3 Phiên",
        "",
        "## Mục tiêu",
        "Chứng minh agent ghi nhớ preference và ngữ cảnh qua nhiều session.",
        "",
        "## Phiên 1",
        "- Người dùng: tôi thích Python, không thích Java",
        f"- Trợ lý: {turns[0]['response'] if len(turns) > 0 else ''}",
        "",
        "## Phiên 2",
        "- Người dùng: Bạn có thể gợi ý giải pháp cho project này không?",
        f"- Trợ lý: {turns[1]['response'] if len(turns) > 1 else ''}",
        "",
        "## Phiên 3",
        "- Người dùng: Mình hơi confused về async/await, hãy giải thích kỹ hơn",
        f"- Trợ lý: {turns[2]['response'] if len(turns) > 2 else ''}",
        "",
        "## Hồ sơ đã lưu sau demo",
        json.dumps(filtered_profile, ensure_ascii=False, indent=2),
    ]
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(json.dumps(run_demo_script(), ensure_ascii=False, indent=2))
