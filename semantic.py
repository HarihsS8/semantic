import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "our", "she", "that", "the", "their", "them", "there",
    "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "with", "would", "you", "your",
}
SYNONYMS = {
    "broken": "damaged",
    "damage": "damaged",
    "computer": "laptop",
    "pc": "laptop",
    "purchase": "buy",
    "refund": "return",
    "client": "customer",
    "seller": "merchant",
}


@dataclass(frozen=True)
class SearchResult:
    text: str
    score: float
    index: int


@dataclass(frozen=True)
class Memory:
    text: str
    metadata: dict[str, str]
    created_at: str


@dataclass(frozen=True)
class MemoryResult:
    memory: Memory
    score: float


@dataclass(frozen=True)
class Analysis:
    text: str
    keywords: list[str]
    entities: dict[str, list[str]]
    intent: tuple[str, float]
    related_meanings: list[str]
    grammatical_relationships: list[dict[str, str]]


class SemanticEngine:
    """Semantic text utilities powered by sentence embeddings with TF-IDF fallback."""

    def __init__(
        self,
        documents: Optional[Iterable[str]] = None,
        model_name: str = "all-MiniLM-L6-v2",
        use_sentence_transformer: bool = True,
    ) -> None:
        self.documents = list(documents or [])
        self.memories: list[Memory] = []
        self.model_name = model_name
        self.use_sentence_transformer = use_sentence_transformer
        self._sentence_model = None
        self._embedding_cache: dict[str, object] = {}
        self._vector_cache: dict[str, dict[str, float]] = {}
        self.document_frequency: dict[str, int] = {}
        self._build_index()

    def _load_sentence_model(self) -> bool:
        if self._sentence_model is not None:
            return True
        if not self.use_sentence_transformer:
            return False
        try:
            from sentence_transformers import SentenceTransformer

            self._sentence_model = SentenceTransformer(self.model_name)
            return True
        except (ImportError, OSError, RuntimeError, ValueError):
            return False

    def _embed(self, text: str) -> Optional[object]:
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        if not self._load_sentence_model():
            return None
        embedding = self._sentence_model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self._embedding_cache[text] = embedding
        return embedding

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [token.lower() for token in TOKEN_PATTERN.findall(text)]

    @classmethod
    def content_tokens(cls, text: str) -> list[str]:
        return [
            SYNONYMS.get(token, token)
            for token in cls.tokenize(text)
            if token not in STOP_WORDS
        ]

    def _build_index(self) -> None:
        self.document_frequency = {}
        self._vector_cache = {}
        for document in self.documents:
            terms = set(self.content_tokens(document))
            for term in terms:
                self.document_frequency[term] = self.document_frequency.get(term, 0) + 1

    def _vector(self, text: str) -> dict[str, float]:
        if text in self._vector_cache:
            return self._vector_cache[text]

        counts = Counter(self.content_tokens(text))
        vector: dict[str, float] = {}
        total_documents = max(len(self.documents), 1)
        for term, count in counts.items():
            frequency = self.document_frequency.get(term, 0)
            if len(self.documents) == 0:
                frequency = 1
            inverse_document_frequency = math.log(
                (total_documents + 1) / (frequency + 1)
            ) + 1
            vector[term] = count * inverse_document_frequency

        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm:
            vector = {term: value / norm for term, value in vector.items()}
        self._vector_cache[text] = vector
        return vector

    def similarity(self, left: str, right: str) -> float:
        left_embedding = self._embed(left)
        right_embedding = self._embed(right)
        if left_embedding is not None and right_embedding is not None:
            score = float(left_embedding @ right_embedding)
            return max(-1.0, min(1.0, score))

        left_vector = self._vector(left)
        right_vector = self._vector(right)
        common_terms = left_vector.keys() & right_vector.keys()
        return sum(left_vector[term] * right_vector[term] for term in common_terms)

    def add_documents(self, documents: Iterable[str]) -> None:
        self.documents.extend(documents)
        self._build_index()

    def search(self, query: str, limit: int = 3) -> list[SearchResult]:
        results = [
            SearchResult(text=text, score=self.similarity(query, text), index=index)
            for index, text in enumerate(self.documents)
        ]
        results.sort(key=lambda result: result.score, reverse=True)
        return [result for result in results[:limit] if result.score > 0]

    def related_meanings(self, text: str, limit: int = 5) -> list[str]:
        """Return words and common synonyms that are semantically related."""
        words = self.content_tokens(text)
        inverse_synonyms: dict[str, set[str]] = {}
        for source, target in SYNONYMS.items():
            inverse_synonyms.setdefault(target, set()).add(source)

        related: list[str] = []
        for word in words:
            canonical = SYNONYMS.get(word, word)
            for synonym in sorted(inverse_synonyms.get(canonical, set())):
                if synonym not in related:
                    related.append(synonym)
            if canonical not in related:
                related.append(canonical)
        return related[:limit]

    def answer(self, question: str, limit: int = 3) -> tuple[str, float]:
        results = self.search(question, limit)
        if not results:
            return ("I could not find an answer in the available documents.", 0.0)
        best = results[0]
        return (best.text, best.score)

    def remember(self, text: str, metadata: Optional[dict[str, str]] = None) -> Memory:
        memory = Memory(
            text=text,
            metadata=metadata or {},
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.memories.append(memory)
        return memory

    def find_similar_memories(
        self,
        query: str,
        limit: int = 3,
        minimum_score: float = 0.0,
    ) -> list[MemoryResult]:
        results = [
            MemoryResult(memory=memory, score=self.similarity(query, memory.text))
            for memory in self.memories
        ]
        results.sort(key=lambda result: result.score, reverse=True)
        return [
            result
            for result in results[:limit]
            if result.score >= minimum_score
        ]

    @staticmethod
    def extract_entities(text: str) -> dict[str, list[str]]:
        patterns = {
            "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "url": r"https?://[^\s]+",
            "money": r"(?:[$€£]\s?\d+(?:,\d{3})*(?:\.\d+)?)",
            "date": r"\b(?:\d{4}-\d{1,2}-\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4})\b",
        }
        entities: dict[str, list[str]] = {}
        for entity_type, pattern in patterns.items():
            matches = list(dict.fromkeys(re.findall(pattern, text, flags=re.I)))
            if matches:
                entities[entity_type] = matches

        person_like = re.findall(
            r"\b(?:Mr\.|Ms\.|Mrs\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?",
            text,
        )
        if person_like:
            entities["person"] = list(dict.fromkeys(person_like))

        organizations = re.findall(
            r"\b[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)*\s+(?:Inc\.?|LLC|Ltd\.?|Corporation|Corp\.?|University)\b",
            text,
        )
        if organizations:
            entities["organization"] = list(dict.fromkeys(organizations))
        return entities

    @staticmethod
    def extract_grammatical_relationships(text: str) -> list[dict[str, str]]:
        """Extract simple subject-relation-object and modifier relationships."""
        relationships: list[dict[str, str]] = []
        sentences = re.split(r"[.!?]+", text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            subject_predicate = re.match(
                r"^(?:The\s+|A\s+|An\s+)?"
                r"([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)?|\b[a-z][A-Za-z]*\b)"
                r"\s+(is|are|was|were|has|have|buys|purchased|returned|fixed|damaged|helps)\s+"
                r"(.+)$",
                sentence,
            )
            if subject_predicate:
                subject, relation, obj = subject_predicate.groups()
                relationships.append({
                    "subject": subject.strip(),
                    "relation": relation,
                    "object": obj.strip(),
                })

            modifier = re.findall(
                r"\b([A-Za-z]+)\s+(laptop|computer|phone|order|refund|issue)\b",
                sentence,
                flags=re.I,
            )
            for adjective, noun in modifier:
                if adjective.lower() not in STOP_WORDS:
                    relationships.append({
                        "type": "modifier",
                        "modifier": adjective,
                        "head": noun,
                    })

            if re.search(r"\b(?:with|for)\s+[A-Za-z0-9$€£.-]+\b", sentence):
                prep = re.search(
                    r"\b(with|for)\s+([A-Za-z0-9$€£.-]+(?:\s+[A-Za-z0-9$€£.-]+)?)",
                    sentence,
                    flags=re.I,
                )
                if prep:
                    relationships.append({
                        "type": "prepositional",
                        "relation": prep.group(1),
                        "object": prep.group(2),
                    })
        return relationships

    @staticmethod
    def extract_keywords(text: str, limit: int = 5) -> list[str]:
        counts = Counter(
            token
            for token in SemanticEngine.tokenize(text)
            if token not in STOP_WORDS and len(token) > 2
        )
        return [word for word, _ in counts.most_common(limit)]

    @staticmethod
    def classify_intent(text: str) -> tuple[str, float]:
        patterns = {
            "greeting": r"\b(hi|hello|hey|good morning|good evening)\b",
            "farewell": r"\b(bye|goodbye|see you|farewell)\b",
            "question": r"\b(what|when|where|who|why|how|which|can|could|should)\b|\?",
            "complaint": r"\b(broken|error|problem|issue|failed|terrible|bad)\b",
            "purchase": r"\b(buy|purchase|order|checkout|price|cost)\b",
            "support": r"\b(help|support|assist|troubleshoot|fix)\b",
        }
        priorities = {
            "complaint": 6,
            "support": 5,
            "purchase": 4,
            "question": 3,
            "farewell": 2,
            "greeting": 1,
        }
        normalized = text.lower()
        matches: list[tuple[str, float]] = []
        for intent, pattern in patterns.items():
            count = sum(
                1 for _ in re.finditer(pattern, normalized, flags=re.I)
            )
            if count:
                matches.append((intent, min(0.99, 0.55 + count * 0.15)))
        if not matches:
            return ("unknown", 0.0)
        return max(matches, key=lambda item: (item[1], priorities[item[0]]))

    def analyze(self, text: str) -> Analysis:
        return Analysis(
            text=text,
            keywords=self.extract_keywords(text),
            entities=self.extract_entities(text),
            intent=self.classify_intent(text),
            related_meanings=self.related_meanings(text),
            grammatical_relationships=self.extract_grammatical_relationships(text),
        )

    def understand_intention(
        self,
        text: str,
        alternatives: Optional[Iterable[str]] = None,
    ) -> tuple[str, float]:
        """Identify the primary intention, optionally against known alternatives."""
        primary = self.classify_intent(text)
        if alternatives:
            normalized_intents = {
                candidate.lower()
                for candidate in alternatives
                if candidate.strip()
            }
            if primary[0] not in normalized_intents:
                return ("unknown", 0.0)
        return primary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sentence-transformer semantic text analysis")
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence Transformers model name",
    )
    parser.add_argument(
        "--no-sentence-transformer",
        action="store_true",
        help="Use the local TF-IDF fallback instead",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("analyze", help="Analyze text")
    analyze_parser = subparsers.choices["analyze"]
    analyze_parser.add_argument("text", nargs="+")

    subparsers.add_parser("similarity", help="Compare two texts")
    similarity_parser = subparsers.choices["similarity"]
    similarity_parser.add_argument("left")
    similarity_parser.add_argument("right")

    subparsers.add_parser("answer", help="Answer a question from a document file")
    answer_parser = subparsers.choices["answer"]
    answer_parser.add_argument("question")
    answer_parser.add_argument("--document", "-d", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    engine = SemanticEngine(
        model_name=args.model,
        use_sentence_transformer=not args.no_sentence_transformer,
    )

    if args.command == "analyze":
        text = " ".join(args.text)
        result = engine.analyze(text)
        print(f"Keywords: {', '.join(result.keywords) or 'none'}")
        print(f"Intent: {result.intent[0]} ({result.intent[1]:.2f})")
        print(
            "Related meanings: "
            + (", ".join(result.related_meanings) or "none")
        )
        print("Entities:")
        if result.entities:
            for entity_type, values in result.entities.items():
                print(f"  {entity_type}: {', '.join(values)}")
        else:
            print("  none")
        print("Grammatical relationships:")
        if result.grammatical_relationships:
            for relationship in result.grammatical_relationships:
                print(f"  {relationship}")
        else:
            print("  none")
    elif args.command == "similarity":
        score = engine.similarity(args.left, args.right)
        print(f"{score:.4f}")
    elif args.command == "answer":
        with open(args.document, "r", encoding="utf-8") as document_file:
            paragraphs = [
                paragraph.strip()
                for paragraph in document_file.read().split("\n\n")
                if paragraph.strip()
            ]
        engine.add_documents(paragraphs)
        answer, score = engine.answer(args.question)
        print(answer)
        print(f"Relevance: {score:.4f}")


if __name__ == "__main__":
    main()
