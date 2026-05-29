from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


ARTICLE_PATTERN = re.compile(r"^(第[一二三四五六七八九十百零两0-9]+条)\s*(.*)$", re.MULTILINE)
ARTICLE_REF_PATTERN = re.compile(r"(第[一二三四五六七八九十百零两0-9]+条)")
LAW_ARTICLE_REF_PATTERN = re.compile(r"《([^》]+)》[^《》\n]{0,80}?(第[一二三四五六七八九十百零两0-9]+条)")
MONEY_PATTERN = re.compile(r"(罚款|没收违法所得|没收非法所得|没收非法财物|没收)\D{0,10}([0-9][0-9,，.]*)\s*(万|亿)?\s*元")
DATE_PATTERN = re.compile(r"(\d{4}年\d{1,2}月\d{1,2}日)")


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def compact_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def make_law_node_id(title: str) -> str:
    return f"law:{title.strip()}"


def make_article_node_id(law_title: str, article_label: str) -> str:
    return f"law_article:{law_title.strip()}::{article_label.strip()}"


def make_case_node_id(case_number: str, case_title: str) -> str:
    base = case_number.strip() or case_title.strip()
    return f"case:{base}"


def load_law_source_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(read_text_file(path))
    except json.JSONDecodeError:
        return {}
    mapping: dict[str, str] = {}
    for item in payload:
        title = compact_text(item.get("title", ""))
        url = compact_text(item.get("url", ""))
        if title and url:
            mapping[title] = url
    return mapping


@dataclass
class ParsedLawArticle:
    id: str
    law_id: str
    law_title: str
    article_label: str
    article_order: int
    text: str
    source_url: str = ""


@dataclass
class ParsedLawDocument:
    id: str
    title: str
    file_path: str
    source_url: str = ""
    articles: list[ParsedLawArticle] = field(default_factory=list)


@dataclass
class CaseCitation:
    law_title: str
    article_label: str
    article_id: str


@dataclass
class MonetaryPenalty:
    kind: str
    amount: float
    raw_text: str


@dataclass
class ParsedCaseDocument:
    id: str
    case_title: str
    case_number: str
    authority: str
    file_path: str
    decision_date: str = ""
    party_names: list[str] = field(default_factory=list)
    penalties: list[MonetaryPenalty] = field(default_factory=list)
    citations: list[CaseCitation] = field(default_factory=list)
    fact_excerpt: str = ""
    source_excerpt: str = ""


def parse_law_file(path: Path, source_map: dict[str, str] | None = None) -> ParsedLawDocument:
    title = path.stem
    source_url = (source_map or {}).get(title, "")
    text = read_text_file(path)

    matches = list(ARTICLE_PATTERN.finditer(text))
    articles: list[ParsedLawArticle] = []
    for index, match in enumerate(matches):
        article_label = compact_text(match.group(1))
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        article_text = compact_text(text[start:end])
        if not article_text:
            continue
        articles.append(
            ParsedLawArticle(
                id=make_article_node_id(title, article_label),
                law_id=make_law_node_id(title),
                law_title=title,
                article_label=article_label,
                article_order=index + 1,
                text=article_text,
                source_url=source_url,
            )
        )

    return ParsedLawDocument(
        id=make_law_node_id(title),
        title=title,
        file_path=str(path),
        source_url=source_url,
        articles=articles,
    )


def extract_fact_excerpt(text: str) -> str:
    markers = ["经查", "经调查", "查明", "经核实"]
    for marker in markers:
        idx = text.find(marker)
        if idx >= 0:
            return compact_text(text[idx : idx + 320])
    return compact_text(text[:320])


def parse_monetary_penalties(text: str) -> list[MonetaryPenalty]:
    items: list[MonetaryPenalty] = []
    for kind, raw_amount, unit in MONEY_PATTERN.findall(text):
        normalized = raw_amount.replace(",", "").replace("，", "")
        try:
            amount = float(normalized)
            if unit == "万":
                amount *= 10000
            elif unit == "亿":
                amount *= 100000000
        except ValueError:
            continue
        items.append(MonetaryPenalty(kind=kind, amount=amount, raw_text=f"{kind}{raw_amount}{unit or ''}元"))
    return items


def parse_case_citations(text: str) -> list[CaseCitation]:
    citations: list[CaseCitation] = []
    seen: set[tuple[str, str]] = set()
    for law_title, article_label in LAW_ARTICLE_REF_PATTERN.findall(text):
        key = (compact_text(law_title), compact_text(article_label))
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        citations.append(
            CaseCitation(
                law_title=key[0],
                article_label=key[1],
                article_id=make_article_node_id(key[0], key[1]),
            )
        )
    return citations


def parse_party_names(text: str) -> list[str]:
    names = set()
    for pattern in (
        r"当事人[:：]\s*([^\n]+)",
        r"被处罚人[:：]\s*([^\n]+)",
        r"相对人[:：]\s*([^\n]+)",
    ):
        for match in re.findall(pattern, text):
            value = compact_text(match)
            if value:
                names.add(value)
    return sorted(names)


def parse_case_file(path: Path) -> ParsedCaseDocument:
    text = read_text_file(path)
    lines = [compact_text(line) for line in text.splitlines() if compact_text(line)]
    case_title = path.stem
    authority = lines[0] if lines else ""

    case_number = ""
    for line in lines[:6]:
        if "号" in line and ("字" in line or "罚" in line):
            case_number = line
            break

    date_matches = DATE_PATTERN.findall(text)
    decision_date = date_matches[-1] if date_matches else ""
    penalties = parse_monetary_penalties(text)
    citations = parse_case_citations(text)
    fact_excerpt = extract_fact_excerpt(text)
    source_excerpt = compact_text(text[:600])

    return ParsedCaseDocument(
        id=make_case_node_id(case_number, case_title),
        case_title=case_title,
        case_number=case_number,
        authority=authority,
        file_path=str(path),
        decision_date=decision_date,
        party_names=parse_party_names(text),
        penalties=penalties,
        citations=citations,
        fact_excerpt=fact_excerpt,
        source_excerpt=source_excerpt,
    )


def extract_query_terms(query: str) -> list[str]:
    query = compact_text(query)
    if not query:
        return []

    terms: list[str] = []
    quoted_laws = re.findall(r"《([^》]+)》", query)
    terms.extend([compact_text(item) for item in quoted_laws if compact_text(item)])
    article_refs = ARTICLE_REF_PATTERN.findall(query)
    terms.extend([compact_text(item) for item in article_refs if compact_text(item)])

    for token in re.findall(r"[\u4e00-\u9fff]{2,12}", query):
        token = compact_text(token)
        if token and token not in terms:
            terms.append(token)

    if not terms:
        terms.append(query)
    return terms[:8]

