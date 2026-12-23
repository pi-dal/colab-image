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
        "English describing framing, lighting, setting, each character's exact clothing/attire/undress state for THIS moment, pose, expression, and action for Qwen-Image-2.1. "
        "CRITICAL SUBJECT COUNT RULE: In `visual_prompt`, refer to every character in `character_ids` ONLY by their exact `{{id}}` token "
        "(for example `{{lin_wan}}` or `{{char_1a99da}}`) — do NOT invent pinyin/English character names or add unrequested background servants/bystanders/onlookers. "
        "Explicitly limit the frame to ONLY the characters listed in `character_ids`. "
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


def _infer_subject_role(card: CharacterCard | None) -> str:
    if not card:
        return "person"
    blob = f"{card.name} {card.appearance} {' '.join(card.aliases or [])}".lower()
    female_hits = ("woman", "female", "girl", "lady", "maid", "wife", "daughter", "娘子", "夫人", "小姐", "丫鬟", "女子", "女")
    male_hits = ("man", "male", "boy", "nobleman", "general", "official", "clerk", "husband", "衙内", "教头", "官", "男")
    if any(k in blob for k in female_hits):
        return "woman"
    if any(k in blob for k in male_hits):
        return "man"
    return "person"


_COMMON_SCENE_STARTERS = {
    "close", "medium", "wide", "low", "high", "full", "extreme", "interior", "exterior",
    "classical", "traditional", "chinese", "intimate", "warm", "soft", "dimly", "blazing",
    "opulent", "focus", "steamy", "sunlit", "dark", "bright", "solo", "two", "group",
    "camera", "shot", "angle", "view", "scene", "woman", "man", "couple", "person",
    "servant", "servants", "maid", "maids", "her", "his", "she", "he", "the", "a", "an",
    "white", "black", "red", "blue", "green", "pink", "gold", "golden", "pale", "silver",
    "nude", "naked", "bare", "sweat", "water", "pool", "bathhouse", "bedroom", "courtyard",
}


def _extract_name_patterns_for_card(cid: str, card: CharacterCard | None) -> list[str]:
    patterns: list[str] = []
    # 1. Explicit {{cid}} placeholder
    patterns.append("{{" + cid + "}}")
    # 2. ASCII cid slug without leading char_ (e.g. char_lin_chong -> "lin chong")
    slug = re.sub(r"^char_", "", cid).replace("_", " ").strip()
    if slug and re.fullmatch(r"[a-zA-Z ]+", slug) and len(slug) >= 3 and not re.fullmatch(r"[0-9a-f]{6}", slug):
        patterns.append(slug)
    # 3. Any ASCII name or alias on the card
    if card:
        for cand in [card.name, *(card.aliases or [])]:
            c = str(cand or "").strip()
            if c and re.fullmatch(r"[a-zA-Z][a-zA-Z .'-]{1,40}", c):
                patterns.append(c)
    return patterns


def _infer_proper_name_gender(text: str, name: str) -> str | None:
    """Heuristically classify an unmapped proper noun in a 2-person English prompt as woman/man."""
    low_name = name.lower()
    if any(k in low_name for k in ("niangzi", "furen", "xiaojie", "lady", "madam", "girl", "miss")):
        return "woman"
    if any(k in low_name for k in ("yanei", "yanenei", "yanene", "lord", "master", "sir", "general")):
        return "man"
    # Check local ~90-char window right after each occurrence of the name
    fem_score = 0
    male_score = 0
    for m in re.finditer(re.escape(name), text):
        win = text[m.end() : m.end() + 90].lower()
        if any(k in win for k in ("her ", "she ", "breasts", "bra", "dress", "gown", "nightgown", "sash", "bracelet", "lipstick")):
            fem_score += 1
        if any(k in win for k in ("his ", "he ", "penis", "erection", "trousers", "chest hair", "muscular chest", "testicle", "groin", "smirk")):
            male_score += 1
    if fem_score > male_score:
        return "woman"
    if male_score > fem_score:
        return "man"
    return None


def _anchor_prompt_subjects(
    visual_prompt: str,
    cid_info: list[tuple[str, CharacterCard | None, str, str]],
    unambiguous_roles: dict[str, str],
) -> str:
    """Replace {{cid}} tokens, ASCII character names/aliases, and unmapped proper nouns / generic
    roles in `visual_prompt` with unified `<imageN>` references so Qwen-Image-2.1 never double-counts
    a character name and `<imageN>` as separate people."""
    out = visual_prompt.strip()
    if not out:
        return out

    used_tags: set[str] = set()

    def _label_for(role: str, tag: str) -> str:
        if tag not in used_tags:
            used_tags.add(tag)
            return f"the {role} ({tag})"
        return f"the {role}"

    # Pass 1: Replace explicit {{cid}} placeholders and known ASCII aliases/slugs
    for cid, card, role, tag in cid_info:
        for pat in _extract_name_patterns_for_card(cid, card):
            if pat.startswith("{{"):
                if pat in out:
                    out = out.replace(pat, _label_for(role, tag), 1)
                    out = out.replace(pat, f"the {role}")
            else:
                rx = re.compile(rf"\b{re.escape(pat)}(?:'s|’s)?\b", flags=re.IGNORECASE)
                if rx.search(out):
                    def _sub_known(m: re.Match[str], _r: str = role, _t: str = tag) -> str:
                        poss = "'s" if m.group(0).endswith(("'s", "’s")) else ""
                        return f"{_label_for(_r, _t)}{poss}"
                    out = rx.sub(_sub_known, out)

    # Pass 2: In scenes with unambiguous woman/man roles, resolve unmapped 2-word capitalized
    # pinyin/translated names (e.g. "Lin Niangzi", "High Yanei", "Gao Yanenei") so they don't
    # create phantom extra people alongside <image1>/<image2>.
    if unambiguous_roles:
        prop_rx = re.compile(r"\b([A-Z][a-z]{1,14}\s+[A-Z][a-z]{1,14})(?:'s|’s)?\b")
        seen_names: list[str] = []
        for m in prop_rx.finditer(out):
            cand = m.group(1)
            w1, w2 = cand.split()
            # Keep if second word isn't a common scene word (e.g. "High Yanei" has "Yanei" not in common words)
            if w1.lower() in _COMMON_SCENE_STARTERS and w2.lower() in _COMMON_SCENE_STARTERS:
                continue
            if w2.lower() in _COMMON_SCENE_STARTERS:
                continue
            if cand not in seen_names:
                seen_names.append(cand)
        for cand in seen_names:
            g = _infer_proper_name_gender(out, cand)
            if g and g in unambiguous_roles:
                tag = unambiguous_roles[g]
                rx = re.compile(rf"\b{re.escape(cand)}(?:'s|’s)?\b")
                def _sub_prop(m: re.Match[str], _r: str = g, _t: str = tag) -> str:
                    poss = "'s" if m.group(0).endswith(("'s", "’s")) else ""
                    return f"{_label_for(_r, _t)}{poss}"
                out = rx.sub(_sub_prop, out)

    # Pass 3: Anchor first generic role mention ('the woman'/'woman', 'the man'/'man') if not yet tagged
    for role, tag in unambiguous_roles.items():
        if role not in ("woman", "man") or tag in used_tags or tag in out:
            continue
        pattern = re.compile(rf"\b((?:the|a)\s+)?({role})\b(?!\s*(?:from\s+)?<image|\s*\(<image)", flags=re.IGNORECASE)
        m = pattern.search(out)
        if m:
            prefix = m.group(1) or ""
            word = m.group(2)
            replacement = f"{prefix}{word} from {tag}"
            used_tags.add(tag)
            out = out[: m.start()] + replacement + out[m.end() :]

    return out


def compile_anchored_scene_prompt(
    *,
    scene: SceneSpec,
    bible: dict[str, CharacterCard],
    anchor_files: dict[str, str | list[str]],
    global_style: str,
    max_refs: int = 8,
    locked_cids: set[str] | None = None,
    max_per_char: int = 1,
) -> tuple[str, list[str]]:
    """Bind character reference images cleanly to <image1>..<imageN>.

    - Defaults to strictly 1 primary reference image per character (`max_per_char=1`).
    - Consolidates face-lock + outfit-decoupling + exact people-count into one compact
      header (no repeated subject mentions that trigger duplicate people in diffusion).
    - Rewrites `{{cid}}`, ASCII aliases, and unmapped pinyin names in `visual_prompt`
      directly to their `<imageN>` tags.
    """
    cap = max(1, min(16, int(max_refs)))
    per_char_cap = max(1, int(max_per_char))
    locked_set = locked_cids or set()
    unique_cids: list[str] = []
    for cid in scene.character_ids:
        if cid not in unique_cids:
            unique_cids.append(cid)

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

    allocated_per_char: dict[str, list[str]] = {cid: [] for cid in unique_cids}
    total_allocated = 0
    round_idx = 0
    while total_allocated < cap:
        progressed = False
        for cid in unique_cids:
            pool = char_ref_pool.get(cid) or []
            if round_idx < len(pool) and len(allocated_per_char[cid]) < per_char_cap:
                allocated_per_char[cid].append(pool[round_idx])
                total_allocated += 1
                progressed = True
                if total_allocated >= cap:
                    break
        if not progressed:
            break
        round_idx += 1

    ref_files: list[str] = []
    extra_clauses: list[str] = []
    role_counts: dict[str, int] = {}
    role_first_tag: dict[str, str] = {}
    cid_info: list[tuple[str, CharacterCard | None, str, str]] = []
    face_lock_items: list[str] = []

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
            role = _infer_subject_role(card)
            role_counts[role] = role_counts.get(role, 0) + 1
            if role not in role_first_tag:
                role_first_tag[role] = f"<image{slots[0]}>"
            cid_info.append((cid, card, role, f"<image{slots[0]}>"))

            if card and cid not in locked_set and card.appearance.strip():
                face_lock_items.append(f"the {role} {prep} {tag_expr} ({card.name}: {card.appearance.strip()})")
            elif card and cid not in locked_set:
                face_lock_items.append(f"the {role} {prep} {tag_expr} ({card.name})")
            else:
                face_lock_items.append(f"the {role} {prep} {tag_expr}")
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

    # Place exact people-count + scene/clothing description FIRST for highest attention weight,
    # followed by concise positive face-only identity grounding (no "original clothing" negative
    # phrasing that triggers pink-elephant outfit copying under Turbo CFG=1.0).
    unambiguous_roles = {r: t for r, t in role_first_tag.items() if role_counts.get(r) == 1}
    grounded_prompt = _anchor_prompt_subjects(scene.visual_prompt, cid_info, unambiguous_roles)

    count_prefix = ""
    total_chars = len(unique_cids)
    if total_chars == 1 and len(face_lock_items) == 1:
        count_prefix = "Solo scene with ONLY ONE person in the entire frame (no second person, no extra people)."
    elif total_chars == 2 and len(face_lock_items) == 2:
        count_prefix = "Two-person scene with ONLY TWO people in the entire frame (no third person, no extra characters, no bystanders)."
    elif face_lock_items:
        count_prefix = f"Scene with strictly ONLY {total_chars} people in the entire frame (no extra bystanders)."

    identity_tail = ""
    if len(face_lock_items) == 1:
        identity_tail = f"Use ONLY the face and hairstyle of {face_lock_items[0]}."
    elif len(face_lock_items) == 2:
        identity_tail = f"Use ONLY the faces and hairstyles of {face_lock_items[0]} and {face_lock_items[1]}."
    elif face_lock_items:
        joined = ", ".join(face_lock_items[:-1]) + f", and {face_lock_items[-1]}"
        identity_tail = f"Use ONLY the faces and hairstyles of {joined}."

    parts = [
        count_prefix,
        grounded_prompt,
        *extra_clauses,
        identity_tail,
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
