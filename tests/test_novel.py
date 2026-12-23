from qwen_colab.novel import (
    ChapterChunk,
    CharacterCard,
    SceneSpec,
    build_director_messages,
    compile_anchored_scene_prompt,
    make_character_id,
    merge_character_bible,
    merge_character_bible_with_remaps,
    parse_director_response,
    render_illustrated_html,
    split_novel_into_chapters,
    subchunk_chapter_for_directing,
)


def test_split_novel_into_chapters_handles_chinese_headings_and_long_text():
    raw = (
        "第一章 雨夜旧巷\n"
        "林晚撑着黑伞走过青石板路，霓虹灯水影晃动。\n\n"
        "第二章 阁楼对峙\n"
        + ("沈舟站在窗前抽烟，风吹起白色窗帘。\n\n" * 120)
    )
    chapters = split_novel_into_chapters(raw, max_chars=900)
    assert chapters[0].title.startswith("第一章")
    assert len(chapters) >= 3
    assert all(len(ch.text) <= 950 for ch in chapters)


def test_parse_director_response_extracts_json_from_fenced_output():
    raw_llm = """Here is the extracted storyboard:
```json
{
  "global_style": "cinematic neo-noir photography, 35mm film grain",
  "characters": [
    {
      "id": "lin_wan",
      "name": "林晚",
      "appearance": "26-year-old East Asian woman, sharp collarbone, Raven-black bob haircut, pale skin, beauty mark under left eye",
      "current_outfit": "soaked dark trench coat over crimson silk slip dress"
    }
  ],
  "scenes": [
    {
      "scene_id": "ch01_s01",
      "excerpt": "林晚撑着黑伞走过青石板路",
      "character_ids": ["lin_wan"],
      "visual_prompt": "Medium full shot in a rain-drenched stone alleyway at night, holding a black umbrella, warm red neon reflections on wet cobblestones"
    }
  ]
}
```
"""
    parsed = parse_director_response(raw_llm)
    assert parsed["global_style"].startswith("cinematic")
    assert parsed["characters"][0]["id"] == "lin_wan"
    assert parsed["scenes"][0]["scene_id"] == "ch01_s01"


def test_merge_character_bible_preserves_immutable_appearance_and_updates_outfit():
    bible: dict[str, CharacterCard] = {}
    bible = merge_character_bible(
        bible,
        [
            {
                "id": "lin_wan",
                "name": "林晚",
                "appearance": "26yo woman, black bob haircut, beauty mark under left eye",
                "current_outfit": "dark trench coat",
            }
        ],
    )
    bible = merge_character_bible(
        bible,
        [
            {
                "id": "lin_wan",
                "name": "林晚",
                "appearance": "",
                "current_outfit": "ivory linen shirt",
            }
        ],
    )
    assert "beauty mark" in bible["lin_wan"].appearance
    assert bible["lin_wan"].current_outfit == "ivory linen shirt"


def test_compile_anchored_scene_prompt_binds_up_to_two_reference_anchors_and_inlines_third():
    bible = {
        "c1": CharacterCard("c1", "林晚", "26yo woman, black bob", "crimson dress"),
        "c2": CharacterCard("c2", "沈舟", "30yo man, silver glasses, scar on jaw", "black waistcoat"),
        "c3": CharacterCard("c3", "陆鸣", "45yo detective, buzzcut, grey beard", "brown leather jacket"),
    }
    scene = SceneSpec(
        scene_id="s1",
        chapter_title="第一章",
        excerpt="三人在酒吧角落对视",
        character_ids=["c1", "c2", "c3"],
        visual_prompt="Tense confrontation at a dimly lit mahogany bar table, whiskey glasses",
    )
    anchors = {"c1": "anchor_c1.png", "c2": "anchor_c2.png", "c3": "anchor_c3.png"}
    # Explicit max_refs=2 keeps overflow fallback to text
    prompt_2, refs_2 = compile_anchored_scene_prompt(
        scene=scene,
        bible=bible,
        anchor_files=anchors,
        global_style="cinematic film still",
        max_refs=2,
    )
    assert refs_2 == ["anchor_c1.png", "anchor_c2.png"]
    assert "<image1>" in prompt_2
    assert "<image2>" in prompt_2
    assert "buzzcut, grey beard" in prompt_2

    # Default max_per_char=1 maps strictly 1 primary portrait per character (prevents extra-person hallucinations)
    multi_anchors = {
        "c1": ["c1_front.png", "c1_side.png", "c1_full.png"],
        "c2": ["c2_front.png", "c2_side.png"],
        "c3": ["c3_front.png"],
    }
    prompt_one_per, refs_one_per = compile_anchored_scene_prompt(
        scene=scene,
        bible=bible,
        anchor_files=multi_anchors,
        global_style="cinematic film still",
    )
    assert refs_one_per == ["c1_front.png", "c2_front.png", "c3_front.png"]
    assert "<image1>" in prompt_one_per and "<image2>" in prompt_one_per and "<image3>" in prompt_one_per

    # Explicit max_per_char=2 supports multi-angle allocation when requested
    prompt_multi, refs_multi = compile_anchored_scene_prompt(
        scene=scene,
        bible=bible,
        anchor_files=multi_anchors,
        global_style="cinematic film still",
        max_refs=5,
        max_per_char=2,
    )
    assert len(refs_multi) == 5
    assert "c1_front.png" in refs_multi and "c1_side.png" in refs_multi
    assert "c2_front.png" in refs_multi and "c2_side.png" in refs_multi
    assert "c3_front.png" in refs_multi
    assert "<image1> and <image2>" in prompt_multi
    assert "<image3> and <image4>" in prompt_multi
    assert "<image5>" in prompt_multi


def test_render_illustrated_html_embeds_chapters_and_images():
    bible = {"c1": CharacterCard("c1", "林晚", "26yo woman, black bob", "crimson dress")}
    chapters_data = [
        {
            "title": "第一章 雨夜",
            "text": "林晚推开木门。\n雨水顺着伞尖滴落。",
            "scenes": [
                {
                    "scene_id": "ch01_s01",
                    "excerpt": "林晚推开木门。",
                    "image_rel_path": "images/ch01_s01.png",
                }
            ],
        }
    ]
    html = render_illustrated_html("雾港夜行", bible, chapters_data, anchor_rel_map={"c1": "anchors/c1.png"})
    assert "雾港夜行" in html
    assert "images/ch01_s01.png" in html
    assert "anchors/c1.png" in html
    assert "林晚推开木门。" in html


def test_build_director_messages_supports_auto_llm_page_allocation():
    ch = ChapterChunk(index=1, title="第一章 长夜", text="段落一。\n\n段落二。")
    msgs = build_director_messages(
        chapter=ch,
        bible={},
        global_style="",
        max_scenes=None,
        pacing="auto_dense",
    )
    assert "decide the number of pages/scenes dynamically" in msgs[0]["content"]
    assert "45-75 words" in msgs[0]["content"]
    assert "ONLY output newly introduced characters" in msgs[0]["content"]
    assert '"page_allocation_mode": "auto_dense"' in msgs[1]["content"]


def test_subchunk_chapter_for_directing_splits_long_chapter_preserving_parent_identity():
    long_body = "\n\n".join([f"第{i}段剧情推进与人物动作描写。" * 25 for i in range(1, 15)])
    ch = ChapterChunk(index=3, title="第三章 暴雨倾城", text=long_body)
    beats = subchunk_chapter_for_directing(ch, beat_max_chars=2200)
    assert len(beats) >= 2
    assert all(b.index == 3 for b in beats)
    assert all(b.title == "第三章 暴雨倾城" for b in beats)


def test_make_character_id_supports_chinese_and_deduplicates():
    cid1 = make_character_id("林娘子")
    assert cid1.startswith("char_")
    cid2 = make_character_id("林娘子", existing_ids={cid1})
    assert cid2 == f"{cid1}_2"
    assert make_character_id("Lin Chong") == "lin_chong"


def test_merge_character_bible_with_remaps_matches_preset_by_name_and_alias():
    preset = {
        "char_lin": CharacterCard(
            id="char_lin",
            name="林娘子",
            appearance="",
            current_outfit="",
            aliases=["张若贞"],
        )
    }
    merged, remaps = merge_character_bible_with_remaps(
        preset,
        [
            {
                "id": "zhang_ruozhen",
                "name": "张若贞",
                "appearance": "graceful Song dynasty woman with oval face and dark hair bun",
                "current_outfit": "pale celadon silk robe",
            }
        ],
    )
    assert list(merged.keys()) == ["char_lin"]
    assert remaps == {"zhang_ruozhen": "char_lin"}
    assert "Song dynasty woman" in merged["char_lin"].appearance
    assert merged["char_lin"].current_outfit == "pale celadon silk robe"


def test_compile_anchored_scene_prompt_handles_blank_appearance_with_custom_anchor():
    bible = {"char_lin": CharacterCard(id="char_lin", name="林娘子", appearance="", current_outfit="")}
    scene = SceneSpec("s1", "第一回", "焚香祷告", ["char_lin"], "Standing inside a candlelit temple hall")
    prompt, refs = compile_anchored_scene_prompt(
        scene=scene,
        bible=bible,
        anchor_files={"char_lin": "anchor_char_lin.png"},
        global_style="cinematic film still",
    )
    assert refs == ["anchor_char_lin.png"]
    assert "(林娘子)" in prompt
    assert "(林娘子: )" not in prompt


def test_compile_anchored_scene_prompt_grounds_subjects_and_omits_conflicting_llm_prose_for_locked_refs():
    bible = {
        "c_lin": CharacterCard(
            id="c_lin",
            name="林娘子",
            appearance="LLM guessed generic face",
            current_outfit="White silk robe",
        ),
        "c_gao": CharacterCard(
            id="c_gao",
            name="高衙内",
            appearance="Handsome young nobleman",
            current_outfit="Green robe",
        ),
    }
    scene = SceneSpec(
        scene_id="s10",
        chapter_title="第十九回",
        excerpt="浴池边",
        character_ids=["c_lin", "c_gao"],
        visual_prompt="Close-up in a steamy bathhouse. The woman leans against the man by the warm pool.",
    )
    prompt, refs = compile_anchored_scene_prompt(
        scene=scene,
        bible=bible,
        anchor_files={"c_lin": ["lin1.png", "lin2.png", "lin3.png"], "c_gao": ["gao1.png"]},
        global_style="cinematic film still",
        locked_cids={"c_lin", "c_gao"},
    )
    # Strictly 1 primary portrait per character -> 2 refs for a 2-person scene (prevents 3rd-person hallucinations!)
    assert refs == ["lin1.png", "gao1.png"]
    assert "ONLY TWO people in the entire frame" in prompt
    assert "original clothing" not in prompt
    assert "Use ONLY the faces and hairstyles" in prompt
    # Locked custom refs omit stale/guessed outfit & appearance text so reference likeness dominates
    assert "White silk robe" not in prompt
    assert "LLM guessed generic face" not in prompt
    # Visual prompt generic subjects are inline-grounded to exact <imageN> slots BEFORE identity tail
    assert "The woman from <image1>" in prompt
    assert "the man from <image2>" in prompt
    assert prompt.index("The woman from <image1>") < prompt.index("Use ONLY the faces and hairstyles")

    # Verify {{cid}} tokens and unmapped pinyin names (Lin Niangzi / High Yanei / Gao Yanenei)
    # are cleanly replaced with unified <image1>/<image2> references so no phantom extra people appear
    scene_pinyin = SceneSpec(
        scene_id="s11",
        chapter_title="第十九回",
        excerpt="浴池",
        character_ids=["c_lin", "c_gao"],
        visual_prompt="Medium shot, bathhouse. Lin Niangzi bare-chested, Gao Yanenei standing behind Lin Niangzi holding her waist.",
    )
    p_pin, refs_pin = compile_anchored_scene_prompt(
        scene=scene_pinyin,
        bible=bible,
        anchor_files={"c_lin": ["lin1.png"], "c_gao": ["gao1.png"]},
        global_style="",
        locked_cids={"c_lin", "c_gao"},
    )
    assert refs_pin == ["lin1.png", "gao1.png"]
    assert "Lin Niangzi" not in p_pin
    assert "Gao Yanenei" not in p_pin
    assert "the woman (<image1>)" in p_pin
    assert "the man (<image2>)" in p_pin

    scene_tok = SceneSpec(
        scene_id="s12",
        chapter_title="第十九回",
        excerpt="对话",
        character_ids=["c_lin", "c_gao"],
        visual_prompt="Close-up. {{c_lin}} looks at {{c_gao}}, while {{c_gao}} smiles.",
    )
    p_tok, _ = compile_anchored_scene_prompt(
        scene=scene_tok,
        bible=bible,
        anchor_files={"c_lin": ["lin1.png"], "c_gao": ["gao1.png"]},
        global_style="",
        locked_cids={"c_lin", "c_gao"},
    )
    assert "{{c_lin}}" not in p_tok and "{{c_gao}}" not in p_tok
    assert "the woman (<image1>)" in p_tok
    assert "the man (<image2>)" in p_tok

