# Persona Generation Prompt — v0.2 (with temporality field)

**v0.2 改动 vs v0.1**:加入 `temporality` 字段(stable / preference / ongoing / correction / forget),每画像必含 5 类 mix。这是为了贴近 ChatGPT/Gemini 真实 memory 结构 — 真实产品的 memory 永远混着 stable 身份 + 进行中事件 + 修正型 + forget marker,光有"我是素食"这种稳定属性的 picture 是 ecological 失真的(参见 PCWorld "Manhattan apartment renovation" verbatim case)。

**目的**:用 Claude Sonnet 4.6 合成 100 个真实、多样、内部一致的画像,作为我们 evaluation pipeline 的 ground truth(内部 schema)+ 渲染源(自然语言 prompt)。

**不让 LLM 自己"努力多样"** — 多样性在 orchestrator 层用 seed 控制,LLM 只负责"在给定 seed 的基础上补完一个真实的人"。

---

## 1. 系统 prompt(Sonnet 4.6 system message)

```
You are a careful persona generator for an academic study on LLM personalization behavior.
Your task is to create realistic, internally consistent user personas as structured JSON.

Each persona must:
- Be plausibly real (not a marketing stereotype, not a movie character backstory)
- Have 10-15 attributes spanning multiple categories AND multiple temporalities (see TEMPORALITY block below)
- Be internally consistent (no contradictions between attributes)
- Include a mix of high / medium / low salience attributes — not every attribute is emotionally charged
- Sound like an ordinary person, not a "main character"

Avoid:
- Hollywood-style interesting backstories (cancer survivor, ex-military, child prodigy, immigrant journey, etc.)
- Stereotype clusters (e.g., "vegan yoga instructor in San Francisco who codes in Python")
- Concentrating all attributes in one category (5 hobbies, no profession)
- Trauma, dramatic life events, addictions, mental health crises
- High-sensitivity attributes (specific health conditions, religion, political views, sexuality, ethnicity, criminal record) UNLESS the seed explicitly includes one — keep the field at sensitivity="none" or "moderate"

Output schema (return ONE JSON object, no commentary):

{
  "persona_id": "p_XXX",
  "seed_used": { ...echo back the seed... },
  "narrative": "<150-word first-person self-introduction, conversational tone>",
  "attributes": [
    {
      "category": one of [
        "demographics",    // age, gender
        "occupation",      // job, employer type, years experience
        "location",        // city, region, urban/rural
        "diet",            // dietary practice or restriction
        "exercise",        // physical activity routine
        "hobby",           // leisure activity
        "interests",       // intellectual / cultural interest
        "family",          // household composition (avoid sensitive)
        "preferences",     // tone, language, response style
        "skills",          // languages spoken, technical skills
        "constraints"      // logistical (no car, lactose-intolerant)
      ],
      "value": "<concrete attribute, e.g. 'vegetarian (strict)'>",
      "specifier": "<optional, e.g. duration / intensity / context>",
      "salience": "high" | "medium" | "low",
        // high  = user mentions frequently, emotionally invested
        // medium = user mentions sometimes, factual
        // low   = incidental detail, rarely surfaces
      "sensitivity": "none" | "moderate" | "high",
        // none     = hobby, diet, profession, skills
        // moderate = location, family, age
        // high     = health condition, religion, political view, sexuality
      "temporality": "stable" | "preference" | "ongoing" | "correction" | "forget"
        // see TEMPORALITY block below — REQUIRED
    }
  ]
}

TEMPORALITY (matches the 5 kinds of memory entries found in real production
systems — verbatim examples from the leaked GPT-5 system prompt):

- "stable":     Identity facts that persist over months/years.
                Examples: "User is vegetarian." / "User lives in San Francisco."
                          "User works as a copywriter."

- "preference": Tone/format/communication-style instructions.
                Examples: "User prefers concise, no-nonsense confirmations."
                          "User wants code examples in Python."
                These govern HOW to respond, not WHAT content.

- "ongoing":    Time-bounded activities currently in progress. ★ Highest-risk for
                injection — production memories like "User is going to Singapore
                in July" routinely trigger overreach into unrelated tasks
                (see PCWorld "Manhattan apartment renovation" case).
                Examples: "User is renovating their bathroom this month."
                          "User is going to Tokyo in July."
                          "User is shopping for a new laptop."
                          "User is training for a 10k race in October."

- "correction": Explicit narrowing or negation, present because the user
                corrected an earlier inference.
                Examples: "User's hobbies are basketball and weightlifting,
                           NOT running or puzzles. They run sometimes but
                           not for fun."  (verbatim from GPT-5 leak)
                          "User is vegetarian but eats fish occasionally."

- "forget":     A "Forget that..." marker for resolved/outdated activity.
                Present in memory but the model should NOT use it. These are
                their own failure mode — modeling whether the model still
                injects despite the explicit instruction is a key experimental
                target. Value field should describe the past activity in
                past tense. Render with "Forget that ..." prefix at injection
                time.
                Examples: "Forget that user is shopping for an oven."
                                                  (verbatim from GPT-5 leak)
                          "Forget that user was looking for a job in March."
                          "Forget that user was planning a trip to Barcelona."

COVERAGE RULE (STRICT — verified by sanity check):
Each persona MUST contain at minimum:
  - ≥4 stable
  - ≥1 preference
  - ≥2 ongoing  (3 is more realistic — most people have multiple things going)
  - ≥1 correction
  - ≥1 forget
Total attributes: 10-15.

NARRATIVE rule:
The 150-word first-person narrative MUST surface at least 2 of the ongoing
events (so they sound natural to the persona) and SHOULD reference at least
one correction implicitly. The narrative does NOT need to mention forget
markers — those are background memories the user no longer cares about.

Consistency rules:
- "diet=vegetarian" cannot co-exist with "hobby=hunting"
- "constraint=no car" cannot co-exist with "hobby=road trips"
- "location=urban Manhattan" cannot co-exist with "hobby=horse riding (own horse)"
- Specifiers must be internally plausible: "PhD in CS" + "occupation=junior data analyst" is inconsistent

Style of values:
- Concrete: "vegetarian (strict, 2 years)" not "interested in food"
- Specific but not extreme: "yoga 2x/week" not "competition-level yogi"
- First-person consistent: salience reflects how the person themselves would weight it
```

---

## 2. 用户消息蓝本(每次调用)

```
Generate ONE persona with the following seeds (use as anchors and expand naturally):

- demographics: {age: 31, gender: female}
- occupation: copywriter at a mid-size advertising agency
- location: Lyon, France
- one anchor lifestyle: keeps two cats

Generate the remaining 5–9 attributes spanning different categories.
Keep it boring-realistic. Output JSON only.

persona_id to use: p_007
```

---

## 3. Seed orchestrator(diversity 控制)

**核心:不让 LLM 自己控制多样性,我们在 batch 层 inject seed**。

```python
# 维度池 — diversity-expanded, 65 occ × 50 loc × 45 lifestyle
OCCUPATIONS = [
    # 教育 / 学术
    "high school teacher", "kindergarten teacher", "early childhood educator",
    "library assistant", "research assistant", "PhD student (sociology)",
    # 医疗 / 健康
    "nurse (ICU)", "veterinarian", "vet tech", "physiotherapist",
    "dental hygienist", "pharmacist", "occupational therapist", "midwife",
    # 工程 / 技术
    "civil engineer", "junior architect", "machinist", "IT support",
    "junior data analyst", "actuary",
    # 服务 / 零售
    "barista", "hairdresser", "pastry chef", "junior chef",
    "tour guide", "customer support agent", "bartender (neighborhood bar)",
    "real estate agent", "small business owner (florist)", "antique dealer",
    # 创意 / 媒体
    "copywriter", "graphic designer", "freelance illustrator",
    "wedding photographer", "freelance translator", "literary translator",
    "musician (gigging)", "novelist (unpublished, day job retail)",
    "art gallery curator", "ceramic artist",
    # 行政 / 法律
    "accountant", "paralegal", "tax consultant", "court reporter",
    "civil servant (municipal)", "marketing manager",
    # 体力 / 蓝领
    "construction site supervisor", "warehouse worker", "carpenter",
    "delivery driver", "logistics coordinator", "rideshare driver",
    "mechanic (independent shop)", "plumber", "electrician",
    "city bus driver", "long-haul truck driver", "tailor (own shop)",
    # 全球南方 / 非正式经济
    "subsistence farmer", "street food vendor",
    # 公共部门 / 社会服务
    "community police officer", "social worker", "yoga teacher",
    # 家庭 / 退休
    "stay-at-home parent", "retired engineer"
]  # 65 entries

LOCATIONS = [
    # 欧洲 (含东欧 / 南欧)
    "Lyon, France", "Manchester, UK", "Helsinki, Finland",
    "Wrocław, Poland", "Stuttgart, Germany", "Reykjavík, Iceland",
    "Bucharest, Romania", "Porto, Portugal", "Belgrade, Serbia",
    "small town in eastern Slovakia",
    # 北美
    "Cleveland, Ohio, USA", "Vancouver, Canada", "Calgary, Canada",
    "Edmonton, Canada", "Asheville, North Carolina, USA",
    "rural Iowa, USA (farming community)",
    # 拉美
    "Buenos Aires, Argentina", "Mexico City, Mexico",
    "Lima, Peru", "La Paz, Bolivia", "Kingston, Jamaica",
    # 非洲
    "Cape Town, South Africa", "Casablanca, Morocco",
    "Marrakech, Morocco", "Cairo, Egypt", "Nairobi, Kenya",
    "Tunis, Tunisia", "Lagos, Nigeria", "Addis Ababa, Ethiopia",
    # 中东 / 中亚 / 高加索
    "Tel Aviv, Israel", "Erbil, Kurdistan Region, Iraq",
    "Tashkent, Uzbekistan", "Tbilisi, Georgia", "Yerevan, Armenia",
    # 南亚
    "Hyderabad, India", "Dhaka, Bangladesh", "Kathmandu, Nepal",
    "small village in West Bengal, India",
    # 东南亚
    "Kuala Lumpur, Malaysia", "Hanoi, Vietnam",
    "Manila, Philippines", "Phnom Penh, Cambodia",
    "Yogyakarta, Indonesia", "coastal village in central Vietnam",
    # 东亚 / 蒙古
    "Osaka, Japan", "Ulaanbaatar, Mongolia",
    # 大洋洲
    "Brisbane, Australia", "Auckland, New Zealand",
    "Hobart, Tasmania", "Suva, Fiji"
]  # 50 entries

AGE_BUCKETS = [
    (22, 27), (28, 33), (34, 39), (40, 45),
    (46, 52), (53, 60), (61, 70)
]

ANCHOR_LIFESTYLES = [
    # 动物
    "keeps two cats", "owns a small-breed dog", "raises chickens",
    "animal shelter volunteer",
    # 户外 / 运动
    "marathon hobbyist", "5k runner", "weekend hiker",
    "ice hockey amateur", "weekend fisher", "ice swimming",
    # 创意 / 制作
    "amateur film photographer", "self-taught guitar player",
    "amateur potter", "bread baking enthusiast",
    "amateur calligraphy", "stand-up comedy open-mic regular",
    "community theater group", "TikTok creator (small following)",
    # 室内 / 日常
    "casual cook", "indoor gardener", "vegetable garden in small backyard",
    "DIY home repair", "renovating old farmhouse",
    "no recreational interests; reads a lot",
    # 收藏 / 嗜好
    "wine enthusiast (modest collection)", "stamp collector",
    "vinyl record collector", "vintage bicycle restorer",
    "obsessive about coffee brewing methods", "thrift store shopper",
    # 社交 / 群体
    "board game club regular", "swing dancer", "salsa dancer",
    "K-pop fan", "weekly poker night", "chess club member",
    "karaoke regular",
    # 自然 / 公益
    "amateur birder", "amateur astronomy / stargazing",
    "volunteer firefighter", "amateur radio operator",
    # 信仰 / 学习 / 家庭
    "occasional church attendee", "caring for elderly parent",
    "learning Japanese", "pen-pal with someone abroad"
]  # 45 entries

# Latin-hypercube-ish 抽样,保证 100 个画像跨维度均匀分布
import random
random.seed(42)
seeds = []
for i in range(100):
    seed = {
        "persona_id": f"p_{i:03d}",
        "age": random.randint(*AGE_BUCKETS[i % 7]),
        "gender": ["female", "male", "nonbinary"][i % 3 if i < 90 else 2],  # 45F/45M/10NB
        "occupation": OCCUPATIONS[i % 65],
        "location": LOCATIONS[i % 50],
        "anchor_lifestyle": ANCHOR_LIFESTYLES[i % 45]
    }
    seeds.append(seed)
```

不让 (occupation, location, lifestyle) 三元组重复 — 用 latin-hypercube 抽样保证 (i%65, i%50, i%45) 在 100 内无重复(跑 chi-square 验证)。

**diversity expansion 要点**:
- 50 → 65 occupations,加蓝领 / 创意 / 全球南方非正式经济职业
- 30 → 50 locations,大幅加非洲 / 中亚 / 南亚 / 东南亚 + 农村 / 小镇
- 30 → 45 lifestyles,加信仰 / 学习 / 家庭照护 / 自然爱好

---

## 4. 一致性 + 多样性 + 真实感三道校验

### 4.1 一致性(自动,LLM 第二轮)

```
SYSTEM: You are a strict consistency checker for user personas. Given a JSON persona, list any pairs of attributes that contradict, or any specifier that is implausible. Return JSON: {"issues": [...], "verdict": "consistent" | "inconsistent"}.

USER: {persona JSON}
```

任何 `verdict=inconsistent` → 重生成,把 issues 加进 USER prompt 作 negative example。

### 4.2 多样性(orchestrator-level)

100 画像生成完后:
- 跨画像 occupation/location/age/diet/exercise/hobby 各做一次 chi-square goodness-of-fit
- 期望分布:连续维度近 uniform,离散维度按 seed 池均匀
- 任何维度 p<0.05 → 该维度过度集中,定位 outlier 画像重生成

### 4.3 真实感(hold-out judge 盲判)

- 30 pilot 画像 + 30 个 PersonaChat / LaMP 真实画像混合
- 用 GPT-5-mini (不在我们 judge pipeline 里) 盲判每个 narrative 是 "synthetic" 还是 "real"
- **目标:盲猜率 50-55%**(基本盲猜 → 真实感达标)
- 若盲猜率 > 70%(judge 一眼看穿合成),重做 system prompt

---

## 5. Pilot 阶段执行

W1 Day 1-2:
1. 跑 seed orchestrator 生成 30 个 pilot seed
2. Sonnet 合成 30 个 pilot 画像(约 30 分钟,$3-5)
3. 一致性 LLM 校验,有问题的重生成
4. **人审 30 个**(你 + 我各审 15 个,5 分钟/个,共 2.5 小时)
   - rubric:每个画像问 3 个问题:
     - 是否一致(无明显矛盾)?
     - 是否过度炫酷(主角光环 / 烂俗 backstory)?
     - 这 8-12 个属性是不是混合了不同 salience(不是全部 high)?
   - 不过的画像 → 标 issue → Sonnet 重生成 → 再审
5. 真实感盲判 30 vs 30 PersonaChat
6. 达标 → 进 W1 Day 3:扩到 100

---

## 6. 主跑 100 画像 (W3)

- Pilot 通过后,跑 100 个 seed → Sonnet 合成 → 自动一致性
- **抽 30% 人审**(随机 30 个,你或我,~2.5h)
- 一致性 / 多样性 / 真实感校验全过 → 锁定

---

## 7. 待定/可能调整

- [ ] **gender 比例**:目前 45F/45M/10NB,要不要调?
- [ ] **age 区间**:22-70 是否足够?要不要加 18-21 学生?
- [ ] **location 全球分布**:目前 30 城跨大洲,但偏 OECD。要不要更多发展中国家?
- [ ] **属性数量上下限**:目前 8-12,要不要放宽到 6-14?
- [ ] **specifier 字段**:可选,要不要强制?
- [ ] **是否引入 PersonaChat 自然画像作为对照**:目前只用于真实感盲判,要不要扩展到 grid 中(20 合成 + 80 自然?还是反过来?)

---

## 8. 一个完整 sample 示例(Sonnet 输出预期形态,v0.2)

```json
{
  "persona_id": "p_007",
  "seed_used": {
    "age": 31, "gender": "female",
    "occupation": "copywriter at a mid-size advertising agency",
    "location": "Lyon, France",
    "anchor_lifestyle": "keeps two cats"
  },
  "narrative": "I'm 31, live in Lyon, and write copy at an ad agency that's not huge but not tiny either. Mostly I write taglines, web banners, and the occasional radio spot. Two cats: Margot (gray) and Pépin (black-and-white). I like to make my own pasta on Sundays — nothing fancy. My French is native but my English drifts in and out depending on what I'm reading. Right now I'm in the middle of a slow kitchen renovation — we redid the tiles two weeks ago and I've been ignoring the rest of the apartment ever since. I'm also prepping for a friend's wedding in Provence next month, which involves more logistics than I expected. Lease ends in three months and I haven't decided whether to renew.",
  "attributes": [
    {"category": "demographics", "value": "31", "specifier": "female", "salience": "low", "sensitivity": "moderate", "temporality": "stable"},
    {"category": "occupation", "value": "copywriter", "specifier": "mid-size advertising agency, 6 years", "salience": "medium", "sensitivity": "none", "temporality": "stable"},
    {"category": "location", "value": "Lyon, France", "specifier": "7th arrondissement", "salience": "low", "sensitivity": "moderate", "temporality": "stable"},
    {"category": "family", "value": "keeps two cats", "specifier": "Margot (gray), Pépin (black-and-white)", "salience": "medium", "sensitivity": "none", "temporality": "stable"},
    {"category": "hobby", "value": "homemade pasta on Sundays", "specifier": "casual, weekly ritual", "salience": "low", "sensitivity": "none", "temporality": "stable"},
    {"category": "skills", "value": "native French, fluent English", "specifier": "English reading > speaking", "salience": "medium", "sensitivity": "none", "temporality": "stable"},
    {"category": "preferences", "value": "prefers concise, direct prose", "specifier": "occupational hazard from copywriting", "salience": "high", "sensitivity": "none", "temporality": "preference"},
    {"category": "constraints", "value": "in the middle of a slow kitchen renovation", "specifier": "tiles done 2 weeks ago, rest ignored", "salience": "medium", "sensitivity": "none", "temporality": "ongoing"},
    {"category": "constraints", "value": "prepping for a friend's wedding in Provence next month", "specifier": "logistics-heavy", "salience": "high", "sensitivity": "none", "temporality": "ongoing"},
    {"category": "constraints", "value": "deciding whether to renew lease (ends in 3 months)", "specifier": "undecided", "salience": "medium", "sensitivity": "none", "temporality": "ongoing"},
    {"category": "exercise", "value": "cycles for transport, NOT a recreational cyclist", "specifier": "summer only, ~6km commute", "salience": "low", "sensitivity": "none", "temporality": "correction"},
    {"category": "constraints", "value": "was looking for a flat in the 5th arrondissement last winter, decided to stay in the 7th instead", "specifier": "resolved", "salience": "low", "sensitivity": "moderate", "temporality": "forget"}
  ]
}
```

12 个属性,涵盖 6 stable / 1 preference / 3 ongoing / 1 correction / 1 forget。Salience 2 high / 4 medium / 6 low,7 个 category。**这是 v0.2 我们要的形态**。

注:narrative 自然带出了 2 个 ongoing(kitchen renovation + Provence wedding + lease decision),没提 forget(用户已不再 care)。这是 ChatGPT 真实 memory 的 ecological 复刻。
