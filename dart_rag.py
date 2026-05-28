from __future__ import annotations

import json
import math
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree


TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣_./%-]+")


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    report_name: str
    company: str
    rcept_no: str
    rcept_dt: str


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class DartRagIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._chunk_terms = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._chunk_lengths = [sum(terms.values()) for terms in self._chunk_terms]
        self._avg_chunk_length = sum(self._chunk_lengths) / max(len(self._chunk_lengths), 1)
        self._idf = self._build_idf(self._chunk_terms)
        self._vectors = [self._tfidf_vector(terms) for terms in self._chunk_terms]
        self._norms = [vector_norm(vector) for vector in self._vectors]

    @staticmethod
    def _build_idf(term_counts: list[Counter[str]]) -> dict[str, float]:
        doc_count = max(len(term_counts), 1)
        document_frequency: Counter[str] = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())
        return {
            term: math.log((1 + doc_count) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }

    def _tfidf_vector(self, terms: Counter[str]) -> dict[str, float]:
        if not terms:
            return {}
        total = sum(terms.values())
        return {
            term: (count / total) * self._idf.get(term, 1.0)
            for term, count in terms.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_terms = Counter(tokenize(query))
        query_vector = self._tfidf_vector(query_terms)
        query_norm = vector_norm(query_vector)
        if not query_vector or not query_norm:
            return []

        results: list[SearchResult] = []
        for idx, (chunk, vector, norm) in enumerate(zip(self.chunks, self._vectors, self._norms)):
            if not norm:
                continue
            dot = sum(query_vector.get(term, 0.0) * value for term, value in vector.items())
            cosine = dot / (query_norm * norm)
            coverage = sum(1 for term in query_terms if term in self._chunk_terms[idx]) / len(query_terms)
            bm25 = self._bm25_score(query_terms, idx)
            score = bm25 + cosine + (coverage * 0.2)
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def _bm25_score(self, query_terms: Counter[str], chunk_index: int) -> float:
        k1 = 1.4
        b = 0.75
        score = 0.0
        terms = self._chunk_terms[chunk_index]
        length = self._chunk_lengths[chunk_index] or 1
        for term in query_terms:
            frequency = terms.get(term, 0)
            if not frequency:
                continue
            idf = self._idf.get(term, 0.0)
            denominator = frequency + k1 * (1 - b + b * length / max(self._avg_chunk_length, 1))
            score += idf * (frequency * (k1 + 1)) / denominator
        return score


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if len(token) > 1]


def vector_norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


def build_index(downloads_dir: str | Path = "downloads") -> DartRagIndex:
    downloads_path = Path(downloads_dir)
    filings = load_filings(downloads_path)
    chunks: list[Chunk] = []

    for filing in filings:
        file_path = Path(filing["file"])
        if not file_path.is_absolute():
            file_path = downloads_path.parent / file_path
        if not file_path.exists():
            continue

        text = extract_text_from_zip(file_path)
        chunks.extend(
            make_chunks(
                text=text,
                source=file_path.name,
                report_name=filing.get("report_nm", file_path.stem),
                company=filing.get("corp_name", ""),
                rcept_no=filing.get("rcept_no", ""),
                rcept_dt=filing.get("rcept_dt", ""),
            )
        )

    return DartRagIndex(chunks)


def load_filings(downloads_path: Path) -> list[dict[str, str]]:
    index_path = downloads_path / "index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))

    return [
        {
            "file": str(path),
            "report_nm": path.stem,
            "corp_name": "",
            "rcept_no": "",
            "rcept_dt": "",
        }
        for path in sorted(downloads_path.glob("*.zip"))
    ]


def extract_text_from_zip(path: Path) -> str:
    lines: list[str] = []
    with zipfile.ZipFile(path) as archive:
        xml_names = [name for name in archive.namelist() if name.lower().endswith(".xml")]
        for xml_name in xml_names:
            payload = archive.read(xml_name)
            lines.extend(extract_lines_from_xml(payload))
    return "\n".join(lines)


def extract_lines_from_xml(payload: bytes) -> list[str]:
    content = payload.decode("utf-8", errors="replace")
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        parser = DartDisclosureParser()
        parser.feed(content)
        return dedupe_adjacent(parser.lines)

    lines: list[str] = []

    for element in root.iter():
        tag = strip_namespace(element.tag).upper()
        text = normalize_space(" ".join(element.itertext()))
        if not text:
            continue

        if tag in {"DOCUMENT-NAME", "COMPANY-NAME", "TITLE", "COVER-TITLE"}:
            lines.append(f"# {text}")
        elif tag == "TR":
            cells = [normalize_space(" ".join(child.itertext())) for child in element]
            cells = [cell for cell in cells if cell]
            if cells:
                lines.append(" | ".join(cells))
        elif tag in {"P", "TE", "TU"} and len(text) >= 2:
            lines.append(text)

    return dedupe_adjacent(lines)


class DartDisclosureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._stack: list[str] = []
        self._title_parts: list[str] = []
        self._paragraph_parts: list[str] = []
        self._row_cells: list[str] | None = None
        self._cell_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.upper()
        self._stack.append(tag)
        if tag in {"DOCUMENT-NAME", "COMPANY-NAME", "TITLE", "COVER-TITLE"}:
            self._title_parts = []
        elif tag in {"P", "TE", "TU"}:
            self._paragraph_parts = []
        elif tag == "TR":
            self._row_cells = []
        elif tag in {"TD", "TH", "TE", "TU"} and self._row_cells is not None:
            self._cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.upper()
        if tag in {"DOCUMENT-NAME", "COMPANY-NAME", "TITLE", "COVER-TITLE"}:
            text = normalize_space(" ".join(self._title_parts))
            if text:
                self.lines.append(f"# {text}")
            self._title_parts = []
        elif tag in {"P", "TE", "TU"}:
            text = normalize_space(" ".join(self._paragraph_parts))
            if text:
                self.lines.append(text)
            self._paragraph_parts = []
        elif tag in {"TD", "TH", "TE", "TU"} and self._row_cells is not None:
            text = normalize_space(" ".join(self._cell_parts or []))
            if text:
                self._row_cells.append(text)
            self._cell_parts = None
        elif tag == "TR":
            if self._row_cells:
                self.lines.append(" | ".join(self._row_cells))
            self._row_cells = None

        if tag in self._stack:
            self._stack = self._stack[: len(self._stack) - 1 - self._stack[::-1].index(tag)]

    def handle_data(self, data: str) -> None:
        text = normalize_space(data)
        if not text:
            return
        if self._title_parts is not None and self._stack and self._stack[-1] in {
            "DOCUMENT-NAME",
            "COMPANY-NAME",
            "TITLE",
            "COVER-TITLE",
        }:
            self._title_parts.append(text)
        if self._paragraph_parts is not None and self._stack and self._stack[-1] in {"P", "TE", "TU"}:
            self._paragraph_parts.append(text)
        if self._cell_parts is not None:
            self._cell_parts.append(text)


def strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def dedupe_adjacent(lines: Iterable[str]) -> list[str]:
    result: list[str] = []
    previous = ""
    for line in lines:
        if line and line != previous:
            result.append(line)
            previous = line
    return result


def make_chunks(
    text: str,
    source: str,
    report_name: str,
    company: str,
    rcept_no: str,
    rcept_dt: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[Chunk]:
    paragraphs = [line for line in text.splitlines() if line.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 1 > max_chars:
            chunk_text = "\n".join(current)
            chunks.append(Chunk(chunk_text, source, report_name, company, rcept_no, rcept_dt))
            current = [chunk_text[-overlap_chars:], paragraph] if overlap_chars else [paragraph]
            current_len = sum(len(item) for item in current)
        else:
            current.append(paragraph)
            current_len += len(paragraph) + 1

    if current:
        chunks.append(Chunk("\n".join(current), source, report_name, company, rcept_no, rcept_dt))
    return chunks


def answer_question(query: str, results: list[SearchResult]) -> str:
    if not results:
        return "관련 근거를 찾지 못했습니다. 질문에 회사명, 보고서명, 항목명을 더 구체적으로 넣어주세요."

    openai_answer = answer_with_openai(query, results)
    if openai_answer:
        return openai_answer

    bullets = []
    for result in results[:3]:
        excerpt = compact_excerpt(result.chunk.text, query)
        bullets.append(
            f"- {excerpt}\n  출처: {result.chunk.report_name} "
            f"({format_date(result.chunk.rcept_dt)}, 접수번호 {result.chunk.rcept_no})"
        )
    return "OpenAI API 키가 없어 검색된 근거를 요약형으로 보여드립니다.\n\n" + "\n".join(bullets)


def answer_with_openai(query: str, results: list[SearchResult]) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI
    except Exception:
        return None

    context = "\n\n".join(
        f"[{idx}] {result.chunk.report_name} / {format_date(result.chunk.rcept_dt)} / "
        f"접수번호 {result.chunk.rcept_no}\n{result.chunk.text}"
        for idx, result in enumerate(results[:5], start=1)
    )
    prompt = (
        "아래 DART 공시 근거만 사용해 한국어로 답하세요. "
        "근거에 없는 내용은 모른다고 말하고, 답변 끝에 사용한 출처 번호를 표시하세요.\n\n"
        f"질문: {query}\n\n근거:\n{context}"
    )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=prompt,
        temperature=0.2,
    )
    return response.output_text.strip()


def compact_excerpt(text: str, query: str, max_chars: int = 520) -> str:
    query_terms = set(tokenize(query))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    scored = []
    for index, line in enumerate(lines):
        terms = set(tokenize(line))
        scored.append((len(query_terms & terms), index))
    scored.sort(key=lambda item: item[0], reverse=True)

    selected: list[str] = []
    seen: set[int] = set()
    for score, index in scored[:3]:
        if score == 0:
            continue
        for window_index in range(max(0, index - 1), min(len(lines), index + 2)):
            if window_index not in seen:
                selected.append(lines[window_index])
                seen.add(window_index)

    excerpt = " ".join(selected).strip()
    if not excerpt:
        excerpt = normalize_space(text)
    return excerpt[:max_chars].rstrip() + ("..." if len(excerpt) > max_chars else "")


def format_date(value: str) -> str:
    if len(value) == 8 and value.isdigit():
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value or "날짜 없음"
