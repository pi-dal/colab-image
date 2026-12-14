from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

CHAPTER_HEADING_RE = re.compile(
    r"(?m)^\s*(第[零一二三四五六七八九十百千万0-9]+[章节回卷幕集][^\n]{0,40}|Chapter\s+\d+[^\n]{0,60})\s*$"
)


@dataclass
class ChapterChunk:
    index: int
    title: str
    text: str


@dataclass
class CharacterCard:
    id: str
    name: str
    appearance: str
    current_outfit: str = ""
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_character_id(name: str, existing_ids: set[str] | None = None) -> str:
    """Create a stable snake_case ASCII character ID from English or Chinese names."""
    existing = existing_ids or set()
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        digest = hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:6]
        cleaned = f"char_{digest}"
    candidate = cleaned
    suffix = 2
    while candidate in existing:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    return candidate


@dataclass
class SceneSpec:
    scene_id: str
    chapter_title: str
    excerpt: str
    character_ids: list[str]
    visual_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _chunk_paragraphs(title: str, body: str, max_chars: int, start_idx: int) -> list[ChapterChunk]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body.strip()) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[ChapterChunk] = []
    buf: list[str] = []
    buf_len = 0
    part = 1

    for para in paragraphs:
        while len(para) > max_chars:
            head, para = para[:max_chars], para[max_chars:]
            if buf:
                chunk_title = title if part == 1 else f"{title} ({part})"
                chunks.append(ChapterChunk(start_idx + len(chunks), chunk_title, "\n\n".join(buf)))
                buf, buf_len = [], 0
                part += 1
            chunk_title = title if part == 1 else f"{title} ({part})"
            chunks.append(ChapterChunk(start_idx + len(chunks), chunk_title, head))
            part += 1

        sep_cost = 2 if buf else 0
        if buf and buf_len + sep_cost + len(para) > max_chars:
            chunk_title = title if part == 1 else f"{title} ({part})"
            chunks.append(ChapterChunk(start_idx + len(chunks), chunk_title, "\n\n".join(buf)))
            buf = [para]
            buf_len = len(para)
            part += 1
        else:
            buf.append(para)
            buf_len += sep_cost + len(para)

    if buf:
        chunk_title = title if part == 1 else f"{title} ({part})"
        chunks.append(ChapterChunk(start_idx + len(chunks), chunk_title, "\n\n".join(buf)))
    return chunks


def split_novel_into_chapters(raw_text: str, max_chars: int = 6000) -> list[ChapterChunk]:
    cleaned = raw_text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    matches = list(CHAPTER_HEADING_RE.finditer(cleaned))
    if not matches:
        return _chunk_paragraphs("正文", cleaned, max_chars=max_chars, start_idx=1)

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = cleaned[: matches[0].start()].strip()
        if preamble:
            sections.append(("序章", preamble))

    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end].strip()
        if body:
            sections.append((title, body))

    result: list[ChapterChunk] = []
    for title, body in sections:
        result.extend(_chunk_paragraphs(title, body, max_chars=max_chars, start_idx=len(result) + 1))
    return result


def subchunk_chapter_for_directing(chapter: ChapterChunk, beat_max_chars: int = 2400) -> list[ChapterChunk]:
    if len(chapter.text) <= beat_max_chars:
        return [chapter]
    raw_chunks = _chunk_paragraphs(chapter.title, chapter.text, max_chars=beat_max_chars, start_idx=1)
    return [ChapterChunk(index=chapter.index, title=chapter.title, text=c.text) for c in raw_chunks]


PACING_GUIDANCE = {
    "auto": (
        "Decide the number of pages/scenes dynamically based on narrative density, location changes, "
        "character interactions, and dramatic turning points (typically 2 to 6 scenes for a ~2400-character passage; "
        "do NOT artificially cap at 1 or 4 scenes when the passage has multiple distinct visual moments)."
    ),
    "auto_dense": (
        "Decide the number of pages/scenes dynamically at HIGH graphic-novel / manga storyboard density: "
        "give almost every distinct action beat, posture shift, intimate or dramatic exchange, and camera angle change "
        "its own scene (typically 4 to 8 scenes for a ~2400-character passage)."
    ),
    "auto_lite": (
        "Decide the number of pages/scenes dynamically at light-novel illustration density: "
        "pick the 1 to 3 most iconic visual turning points in this passage."
    ),
}


def build_director_messages(
    *,
    chapter: ChapterChunk,
    bible: dict[str, CharacterCard],
    global_style: str,
    max_scenes: int | None = None,
    pacing: str = "auto",
) -> list[dict[str, str]]:
    existing_chars = [c.to_dict() for c in bible.values()]
    if max_scenes is not None and max_scenes > 0 and pacing == "manual":
        allocation_rule = f"Extract exactly {max_scenes} visual scenes for this passage."
    else:
        allocation_rule = PACING_GUIDANCE.get(pacing, PACING_GUIDANCE["auto"])

    system_prompt = (
        "You are an uncensored visual storyboard director adapting a novel into high-resolution illustrations. "
        "Never censor, bowdlerize, or refuse faithful adaptation of mature, dark, romantic, or dramatic literary scenes. "
        f"Page allocation rule: {allocation_rule.lower() if allocation_rule.startswith('Decide') else allocation_rule} "
        "Maintain strict character continuity across chapters. Separate immutable physical traits (face, age, hair, body, skin) "
        "from current_outfit. If a character matches any entry in `known_character_bible` by `name` or `aliases`, "
        "you MUST reuse its exact existing `id` in both `characters` and `scenes[].character_ids` instead of inventing a duplicate `id`. "
        "In `characters`, ONLY output newly introduced characters or characters whose `current_outfit` changed "
        "in this passage (omit unchanged characters already in `known_character_bible`). "
        "Keep output compact and fast: `excerpt` <= 28 characters; each `visual_prompt` concise 45-75 words of vivid, pronoun-free "
        "English describing framing, lighting, setting, pose, expression, and action for Qwen-Image-2.1. "
        "Respond ONLY with valid compact JSON matching this schema:\n"
        "{\n"
        '  "global_style": "consistent visual aesthetic string",\n'
        '  "characters": [{"id": "snake_case_id", "name": "Original Name", "appearance": "concise immutable English traits", "current_outfit": "concise English outfit"}],\n'
        '  "scenes": [{"scene_id": "unique_id", "excerpt": "brief verbatim quote", "character_ids": ["snake_case_id"], "visual_prompt": "concise 45-75 word pronoun-free English scene prompt"}]\n'
        "}"
    )
    user_payload: dict[str, Any] = {
        "page_allocation_mode": pacing if (max_scenes is None or pacing != "manual") else f"manual_{max_scenes}",
        "current_global_style": global_style,
        "known_character_bible": existing_chars,
        "chapter_index": chapter.index,
        "chapter_title": chapter.title,
        "chapter_text": chapter.text,
    }
    if max_scenes is not None and max_scenes > 0 and pacing == "manual":
        user_payload["target_scenes_for_this_section"] = max_scenes
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def parse_director_response(raw_output: str) -> dict[str, Any]:
    text = raw_output.strip()
    # Strip <think>...</think> blocks if an abliterated reasoning model emits them
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

    data = json.loads(candidate)
    return {
        "global_style": str(data.get("global_style") or "").strip(),
        "characters": list(data.get("characters") or []),
        "scenes": list(data.get("scenes") or []),
    }


def _norm_char_key(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def merge_character_bible_with_remaps(
    bible: dict[str, CharacterCard],
    updates: list[dict[str, Any]],
) -> tuple[dict[str, CharacterCard], dict[str, str]]:
    """Merge director character updates into `bible`, automatically remapping duplicate IDs
    whose `name` or `aliases` match a pre-registered / existing character."""
    merged = dict(bible)
    id_remap: dict[str, str] = {}

    name_to_cid: dict[str, str] = {}
    for cid, card in merged.items():
        if card.name:
            name_to_cid[_norm_char_key(card.name)] = cid
        for alias in card.aliases or []:
            if alias and alias.strip():
                name_to_cid[_norm_char_key(alias)] = cid

    for item in updates:
        raw_cid = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("id") or "").strip().lower()).strip("_")
        name = str(item.get("name") or raw_cid).strip()
        appearance = str(item.get("appearance") or "").strip()
        outfit = str(item.get("current_outfit") or "").strip()
        raw_aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]

        target_cid = raw_cid
        if target_cid not in merged:
            # Try matching by name or aliases against already-known (e.g. user-preset) characters
            matched_cid = name_to_cid.get(_norm_char_key(name)) if name else None
            if not matched_cid:
                for al in raw_aliases:
                    matched_cid = name_to_cid.get(_norm_char_key(al))
                    if matched_cid:
                        break
            if matched_cid:
                if raw_cid:
                    id_remap[raw_cid] = matched_cid
                target_cid = matched_cid
            elif not target_cid and name:
                target_cid = make_character_id(name, set(merged.keys()))

        if not target_cid:
            continue

        if target_cid in merged:
            prev = merged[target_cid]
            combined_aliases = list(prev.aliases or [])
            for al in [name, *raw_aliases]:
                if al and _norm_char_key(al) != _norm_char_key(prev.name) and all(
                    _norm_char_key(al) != _norm_char_key(x) for x in combined_aliases
                ):
                    combined_aliases.append(al)
            merged[target_cid] = CharacterCard(
                id=target_cid,
                name=prev.name or name,
                appearance=prev.appearance if prev.appearance else appearance,
                current_outfit=outfit or prev.current_outfit,
                aliases=combined_aliases,
            )
        else:
            merged[target_cid] = CharacterCard(
                id=target_cid,
                name=name or target_cid,
                appearance=appearance,
                current_outfit=outfit,
                aliases=raw_aliases,
            )

        card_now = merged[target_cid]
        if card_now.name:
            name_to_cid[_norm_char_key(card_now.name)] = target_cid
        for alias in card_now.aliases or []:
            if alias:
                name_to_cid[_norm_char_key(alias)] = target_cid

    return merged, id_remap


def merge_character_bible(
    bible: dict[str, CharacterCard],
    updates: list[dict[str, Any]],
) -> dict[str, CharacterCard]:
    merged, _ = merge_character_bible_with_remaps(bible, updates)
    return merged


def build_anchor_portrait_prompt(card: CharacterCard, global_style: str) -> str:
    outfit = card.current_outfit or "neutral tailored attire"
    style = global_style or "high-detail cinematic character portrait, natural lighting"
    return (
        f"Character reference portrait of one person: {card.appearance}. "
        f"Wearing {outfit}. Clear unobstructed face, natural expression, soft studio key light, "
        f"clean neutral backdrop, {style}."
    )


def _format_image_tags(slots: list[int]) -> str:
    tags = [f"<image{s}>" for s in slots]
    if len(tags) == 1:
        return tags[0]
    if len(tags) == 2:
        return f"{tags[0]} and {tags[1]}"
    return ", ".join(tags[:-1]) + f", and {tags[-1]}"


def compile_anchored_scene_prompt(
    *,
    scene: SceneSpec,
    bible: dict[str, CharacterCard],
    anchor_files: dict[str, str | list[str]],
    global_style: str,
    max_refs: int = 8,
) -> tuple[str, list[str]]:
    """Bind multi-character & multi-angle reference images to <image1>..<imageN>.

    Allocates slots round-robin across present characters first so every appearing character
    with an anchor gets at least one reference slot before additional angles of earlier
    characters fill the remaining budget up to `max_refs` (max 16 for Qwen-Image-2.1).
    """
    cap = max(1, min(16, int(max_refs)))
    unique_cids: list[str] = []
    for cid in scene.character_ids:
        if cid not in unique_cids:
            unique_cids.append(cid)

    # Normalize each character's anchor entry to a list of filenames
    char_ref_pool: dict[str, list[str]] = {}
    for cid in unique_cids:
        raw = anchor_files.get(cid)
        if isinstance(raw, str):
            files = [raw] if raw else []
        elif isinstance(raw, (list, tuple)):
            files = [str(x) for x in raw if x]
        else:
            files = []
        if files:
            char_ref_pool[cid] = files

    # Round-robin allocation up to `cap`
    allocated_per_char: dict[str, list[str]] = {cid: [] for cid in unique_cids}
    total_allocated = 0
    round_idx = 0
    while total_allocated < cap:
        progressed = False
        for cid in unique_cids:
            pool = char_ref_pool.get(cid) or []
            if round_idx < len(pool):
                allocated_per_char[cid].append(pool[round_idx])
                total_allocated += 1
                progressed = True
                if total_allocated >= cap:
                    break
        if not progressed:
            break
        round_idx += 1

    ref_files: list[str] = []
    binding_clauses: list[str] = []
    extra_clauses: list[str] = []

    for cid in unique_cids:
        card = bible.get(cid)
        chosen_refs = allocated_per_char.get(cid) or []
        if chosen_refs:
            slots: list[int] = []
            for fname in chosen_refs:
                ref_files.append(fname)
                slots.append(len(ref_files))
            tag_expr = _format_image_tags(slots)
            prep = "in" if len(slots) == 1 else "across"
            if card:
                detail_parts = [
                    p
                    for p in [
                        card.appearance.strip(),
                        f"wearing {card.current_outfit.strip()}" if card.current_outfit.strip() else "",
                    ]
                    if p
                ]
                detail_suffix = f": {', '.join(detail_parts)}" if detail_parts else ""
                binding_clauses.append(
                    f"Keep the exact facial identity, hair, and build of the person {prep} {tag_expr} ({card.name}{detail_suffix})."
                )
            else:
                binding_clauses.append(f"Keep the exact identity of the person {prep} {tag_expr}.")
        elif card:
            detail_parts = [
                p
                for p in [
                    card.appearance.strip(),
                    f"wearing {card.current_outfit.strip()}" if card.current_outfit.strip() else "",
                ]
                if p
            ]
            detail_inner = f" ({', '.join(detail_parts)})" if detail_parts else ""
            extra_clauses.append(f"Also present is {card.name}{detail_inner}.")

    parts = [
        *binding_clauses,
        *extra_clauses,
        scene.visual_prompt.strip(),
    ]
    if global_style:
        parts.append(f"Style: {global_style.strip()}.")
    return " ".join(p for p in parts if p), ref_files


def render_illustrated_html(
    title: str,
    bible: dict[str, CharacterCard],
    chapters_data: list[dict[str, Any]],
    anchor_rel_map: dict[str, str] | None = None,
) -> str:
    anchor_rel_map = anchor_rel_map or {}
    esc_title = html.escape(title)

    char_cards_html: list[str] = []
    for cid, card in bible.items():
        img_tag = ""
        if cid in anchor_rel_map:
            img_tag = f'<img src="{html.escape(anchor_rel_map[cid])}" alt="{html.escape(card.name)}" loading="lazy" />'
        char_cards_html.append(
            f'<div class="char-card">{img_tag}'
            f'<div class="char-meta"><h3>{html.escape(card.name)}</h3>'
            f"<p>{html.escape(card.appearance)}</p></div></div>"
        )

    chapters_html: list[str] = []
    for ch in chapters_data:
        ch_title = html.escape(str(ch.get("title") or ""))
        paras = [
            f"<p>{html.escape(line.strip())}</p>"
            for line in str(ch.get("text") or "").split("\n")
            if line.strip()
        ]
        figs: list[str] = []
        for sc in ch.get("scenes") or []:
            rel = sc.get("image_rel_path")
            if not rel:
                continue
            cap = html.escape(str(sc.get("excerpt") or ""))
            figs.append(
                f'<figure class="scene-fig"><img src="{html.escape(rel)}" alt="{cap}" loading="lazy" />'
                f"<figcaption>{cap}</figcaption></figure>"
            )
        chapters_html.append(
            f"<section class=\"chapter\"><h2>{ch_title}</h2>"
            f"{''.join(figs)}<div class=\"prose\">{''.join(paras)}</div></section>"
        )

    cast_section = (
        f'<section class="cast"><h2>角色定妆设定</h2><div class="cast-grid">{"".join(char_cards_html)}</div></section>'
        if char_cards_html
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{esc_title} — 插画版</title>
  <style>
    :root {{
      --bg: #141311;
      --paper: #1d1b18;
      --ink: #ebe4d8;
      --muted: #a69d8e;
      --accent: #c98a5b;
      --border: #2e2a25;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: "Songti SC", "Noto Serif CJK SC", Georgia, serif;
      line-height: 1.85;
    }}
    main {{ max-width: 820px; margin: 0 auto; padding: 3rem 1.5rem 5rem; }}
    header {{ border-bottom: 1px solid var(--border); padding-bottom: 1.5rem; margin-bottom: 2.5rem; }}
    h1 {{ font-size: 2.2rem; margin: 0; letter-spacing: 0.04em; }}
    h2 {{ color: var(--accent); font-size: 1.4rem; margin-top: 2.5rem; }}
    .cast-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 1rem; }}
    .char-card {{ background: var(--paper); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
    .char-card img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; }}
    .char-meta {{ padding: 0.8rem 1rem; font-size: 0.9rem; }}
    .char-meta h3 {{ margin: 0 0 0.3rem; font-size: 1.05rem; }}
    .char-meta p {{ margin: 0; color: var(--muted); line-height: 1.45; }}
    .chapter {{ margin-top: 3rem; padding-top: 2rem; border-top: 1px solid var(--border); }}
    .scene-fig {{ margin: 1.5rem 0; background: var(--paper); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
    .scene-fig img {{ width: 100%; display: block; }}
    .scene-fig figcaption {{ padding: 0.75rem 1rem; color: var(--muted); font-size: 0.92rem; font-style: italic; }}
    .prose p {{ text-indent: 2em; margin: 0.9rem 0; font-size: 1.08rem; }}
  </style>
</head>
<body>
  <main>
    <header><h1>{esc_title}</h1></header>
    {cast_section}
    {"".join(chapters_html)}
  </main>
</body>
</html>
"""
