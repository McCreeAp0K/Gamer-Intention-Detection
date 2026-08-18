#!/usr/bin/env python3
"""
Generate a tool-routing dataset for fine-tuning a small model (Llama-3.2-1B) to
replace the first (routing) hop of SteamLite's agent loop.

Output is OpenAI/ShareGPT-style JSONL consumable by LLaMA-Factory, MLX-LM, or TRL:

    {"messages": [
       {"role": "system", "content": "..."},
       {"role": "user", "content": "..."},
       {"role": "assistant", "tool_calls": [{"type": "function",
          "function": {"name": "...", "arguments": "{...}"}}]}
    ]}

The `none` class emits a plain assistant message instead of tool_calls — those are
turns the injected RAG CONTEXT already answers, so calling a tool wastes a hop.

Catalog slots mirror the seeded dev database so utterances reference real titles,
tags and order numbers. Deterministic: seeded RNG, no network, no model calls.

Usage:
    python3 generate.py                 # writes train.jsonl / eval.jsonl
    python3 generate.py --stats         # also print class balance
"""

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
SEED = 20260813

SYSTEM = (HERE / "system_prompt.txt").read_text().strip()

# ---------------------------------------------------------------- catalog slots
# Mirrors the dev seed data (games table).
TITLES = ["Elden Realms", "Galaxy Command", "Pixel Hollow", "Dragon Tactics"]
TAGS = ["Open World", "RPG", "Fantasy", "Souls-like", "Strategy", "4X", "Space",
        "Sci-Fi", "Indie", "Platformer", "Pixel Art", "Adventure", "Tactics",
        "Turn-Based"]
# Colloquial genre words users actually type — these are the terms a generic
# embedding/zero-shot model tends to miss.
GENRES_ZH = ["类魂", "开放世界", "策略", "回合制", "像素", "独立游戏", "太空",
             "战术", "角色扮演", "平台跳跃", "4X", "科幻", "奇幻", "刷宝"]
GENRES_EN = ["soulslike", "open world", "strategy", "turn-based", "pixel art",
             "indie", "space sim", "tactics", "RPG", "platformer", "roguelike"]
DEVS = ["FromForge", "NovaByte", "TinyPixel"]
ORDER_NOS = ["SL1785163245006917E13", "SL178516330329131E717",
             "SL1785163331229292098", "SL178516333124269B189",
             "SL17856858586661F1924", "SL178568579836550BD06"]
PRICES = ["$20", "$35", "$60", "200 块", "50 美金", "100 元"]

# --------------------------------------------------------------- template banks
# Each entry: (template, tool, args_builder). {slot} placeholders filled below.

SEARCH_TEMPLATES = [
    # zh — discovery
    ("有没有{genre_zh}的游戏", "genre_zh"),
    ("推荐几个{genre_zh}游戏", "genre_zh"),
    ("我想找{genre_zh}类型的，有啥好玩的", "genre_zh"),
    ("你们店里有{genre_zh}吗", "genre_zh"),
    ("{genre_zh}游戏都有哪些", "genre_zh"),
    ("给我看看{genre_zh}的", "genre_zh"),
    ("有什么类似{title}的游戏", "title"),
    ("{title}多少钱", "title"),
    ("{title}现在什么价格", "title"),
    ("{title}还有货吗", "title"),
    ("{title}库存还有多少", "title"),
    ("{title}是什么类型的游戏", "title"),
    ("{title}这游戏讲什么的", "title"),
    ("{dev}出过哪些游戏", "dev"),
    ("{dev}还有别的作品吗", "dev"),
    ("{price}以内有什么推荐", "price"),
    ("预算{price}，买啥好", "price"),
    ("最便宜的游戏是哪个", None),
    ("你们一共有多少款游戏", None),
    ("有打折的游戏吗", None),
    ("哪个游戏最贵", None),
    ("列一下所有在售的游戏", None),
    ("{genre_zh}和{genre_zh2}都有的游戏有吗", "genre_pair_zh"),
    ("{title}和{title2}哪个便宜", "title_pair"),
    # en — discovery
    ("do you have any {genre_en} games", "genre_en"),
    ("recommend me a {genre_en} game", "genre_en"),
    ("looking for something {genre_en}", "genre_en"),
    ("what {genre_en} titles do you carry", "genre_en"),
    ("show me {genre_en} games", "genre_en"),
    ("anything like {title}?", "title"),
    ("how much is {title}", "title"),
    ("what's the price of {title}", "title"),
    ("is {title} in stock", "title"),
    ("how many copies of {title} are left", "title"),
    ("what genre is {title}", "title"),
    ("tell me about {title}", "title"),
    ("what else did {dev} make", "dev"),
    ("games under {price}", "price"),
    ("cheapest game you have", None),
    ("list everything you sell", None),
    ("any games on sale", None),
    ("which game is the most expensive", None),
    ("compare {title} and {title2}", "title_pair"),
]

ORDER_TEMPLATES = [
    # zh
    "我的订单呢",
    "查一下我的订单",
    "我买的东西到了吗",
    "我上次买的游戏激活码在哪",
    "激活码怎么还没给我",
    "我的密钥呢",
    "刚才付款成功了吗",
    "钱扣了但是没收到激活码",
    "我的支付状态是什么",
    "订单 {order_no} 现在什么状态",
    "帮我查订单 {order_no}",
    "{order_no} 这单付款了没",
    "{order_no} 的激活码发我一下",
    "我这个月买了几个游戏",
    "我的退款申请到哪一步了",
    "我那笔退款什么时候到账",
    "我买过 {title} 吗",
    "我的库里有 {title} 没有",
    "我一共花了多少钱",
    "我最近的订单是哪个",
    "我有没有未付款的订单",
    "有个订单一直是待支付，怎么回事",
    "我的订单被取消了？为什么",
    "我秒杀抢到的那单呢",
    # en
    "where is my order",
    "check my orders",
    "did my payment go through",
    "where's my activation key",
    "I paid but got no key",
    "what's the status of order {order_no}",
    "look up {order_no}",
    "is {order_no} paid",
    "send me the key for {order_no}",
    "how many games have I bought",
    "status of my refund",
    "when will my refund arrive",
    "did I already buy {title}",
    "is {title} in my library",
    "how much have I spent in total",
    "what's my most recent order",
    "do I have any unpaid orders",
    "one of my orders is stuck as pending",
    "why was my order cancelled",
    "what about the order from the flash sale",
    # more slot-bearing variants for surface diversity
    "我买的 {title} 激活码呢",
    "{title} 我付款了但没收到",
    "我的 {title} 订单什么状态",
    "{title} 我能退款吗，我已经买了",
    "{order_no} 这单是什么时候下的",
    "{order_no} 能取消吗",
    "{order_no} 花了多少钱",
    "我买 {genre_zh} 游戏花了多少",
    "where's my key for {title}",
    "I paid for {title} but nothing arrived",
    "status of my {title} order",
    "I bought {title}, can I refund it",
    "when did I place {order_no}",
    "can I cancel {order_no}",
    "how much was {order_no}",
    "我的账户余额还有多少",
    "我的消费记录能导出吗",
    "我这单为什么显示待支付",
    "我有几个订单超时了",
    "帮我看下我最贵的一单",
    "我第一次下单是什么时候",
    "my order history please",
    "show me my unpaid orders",
    "which of my orders expired",
    "my biggest purchase so far",
    "when was my first order",
]

WEB_TEMPLATES = [
    # zh
    "{title} 有 DLC 吗",
    "{title} 最近更新了什么",
    "{title} 什么时候出续作",
    "{title} 的评价怎么样",
    "{title} 好评还是差评",
    "{title} 能在 Switch 上玩吗",
    "{title} 有中文吗",
    "{title} 配置要求高不高",
    "{genre_zh}类今年有什么新作",
    "最近有什么新游戏发布",
    "今年 TGA 提名有哪些",
    "Steam 夏促什么时候开始",
    "{dev} 的新作有消息了吗",
    "{title} 打折过吗，历史最低价多少",
    "{title} 多少小时能通关",
    "{title} 有多人模式吗",
    "现在游戏圈有什么大新闻",
    "PS6 什么时候发布",
    # en
    "does {title} have DLC",
    "what's in the latest {title} patch",
    "when is {title} 2 coming out",
    "reviews for {title}",
    "is {title} any good",
    "is {title} on Switch",
    "does {title} support co-op",
    "system requirements for {title}",
    "any new {genre_en} releases this year",
    "what games came out recently",
    "when is the next Steam sale",
    "any news from {dev}",
    "historical low price for {title}",
    "how long does {title} take to beat",
    "latest gaming news",
    "when does GTA 6 launch",
]

# Politeness / filler wrappers. Real users rarely send a bare keyword — wrapping
# a fraction of every class keeps the router from latching onto sentence length
# or leading particles as a shortcut feature.
PREFIXES_ZH = ["", "", "", "请问", "你好，", "哎", "麻烦问一下，", "想问下，",
               "帮我看看，", "那个，", "问一下，"]
PREFIXES_EN = ["", "", "", "hey, ", "hi, ", "quick question — ", "sorry, ",
               "can you tell me — ", "just wondering, "]
SUFFIXES_ZH = ["", "", "", "？", "谢谢", "，谢谢", "呀", "呢", "啊", "，急"]
SUFFIXES_EN = ["", "", "", "?", " please", " thanks", ", thanks!"]


def is_cjk(s):
    return any("一" <= ch <= "鿿" for ch in s)


def decorate(rng, text, p=0.45):
    """Occasionally wrap an utterance in a natural prefix/suffix."""
    if rng.random() > p:
        return text
    if is_cjk(text):
        out = rng.choice(PREFIXES_ZH) + text
        suf = rng.choice(SUFFIXES_ZH)
        # Avoid doubling terminal punctuation.
        if suf and not out.endswith(("？", "?", "。", "，")):
            out += suf
        return out
    out = rng.choice(PREFIXES_EN) + text
    suf = rng.choice(SUFFIXES_EN)
    if suf and not out.endswith(("?", ".", "!")):
        out += suf
    return out


# `none` = the injected RAG CONTEXT (store policy FAQs, seeded knowledge base)
# already answers this, or it's pure chit-chat. Calling a tool burns a hop.
NONE_TEMPLATES = [
    # zh — policy / how-to (these live in the knowledge base)
    "退款政策是什么",
    "怎么申请退款",
    "多久之内可以退款",
    "激活码是怎么发放的",
    "购买后多久能拿到激活码",
    "支持哪些支付方式",
    "支付流程是怎样的",
    "订单多久不付款会取消",
    "秒杀规则是什么",
    "秒杀每人能买几份",
    "怎么注册账号",
    "忘记密码怎么办",
    "你们是什么网站",
    "你能帮我做什么",
    "客服电话是多少",
    "游戏可以送给朋友吗",
    "买了之后能在几台电脑上激活",
    "你好",
    "在吗",
    "谢谢",
    "好的明白了",
    # en — policy / how-to / chit-chat
    "what's your refund policy",
    "how do refunds work",
    "how are keys delivered",
    "how long until I get my key",
    "what payment methods do you accept",
    "how does checkout work",
    "when do unpaid orders expire",
    "how does the flash sale work",
    "how many can I buy in a flash sale",
    "how do I create an account",
    "I forgot my password",
    "what is this site",
    "what can you do",
    "can I gift a game",
    "hello",
    "hi there",
    "thanks!",
    "ok got it",
    # slot-bearing policy questions — same intent, varied surface form
    "买 {title} 之后多久能拿到激活码",
    "{title} 买了能退吗",
    "{title} 支持哪些支付方式",
    "买 {genre_zh} 游戏也能退款吗",
    "how long after buying {title} do I get the key",
    "can I refund {title} after buying",
    "is {title} eligible for a refund",
    "do you take credit cards for {title}",
    "订单支付超时是多少分钟",
    "支付失败了会自动退款吗",
    "一个账号能绑定几台设备",
    "激活码是一次性的吗",
    "可以用优惠券吗",
    "有会员制度吗",
    "怎么修改我的邮箱",
    "账号可以注销吗",
    "你们支持哪些语言",
    "网站什么时候上线的",
    "how many devices can I activate on",
    "are keys single-use",
    "do you support coupons",
    "is there a membership tier",
    "how do I change my email",
    "can I delete my account",
    "what languages do you support",
    "who are you",
    "are you a bot",
    "good morning",
    "bye",
    "that's all",
    "never mind",
    "没事了",
    "算了",
    "再见",
    "你是机器人吗",
    "你叫什么名字",
]

# Deliberate near-miss pairs. These are the boundary the router most often gets
# wrong; a zero-shot model tends to collapse them onto one class.
HARD_PAIRS = [
    # policy (none) vs. this user's specific case (lookup_my_orders)
    ("退款政策是什么", "none", None),
    ("我的退款到哪了", "lookup_my_orders", {}),
    ("how do refunds work", "none", None),
    ("where's my refund", "lookup_my_orders", {}),
    ("激活码一般多久发", "none", None),
    ("我的激活码还没到", "lookup_my_orders", {}),
    ("how are keys delivered", "none", None),
    ("my key never arrived", "lookup_my_orders", {}),
    ("秒杀每人限购几份", "none", None),
    ("我秒杀那单成功了吗", "lookup_my_orders", {}),
    # catalog (search_games) vs. outside info (web_search)
    ("Elden Realms 多少钱", "search_games", {"query": "Elden Realms"}),
    ("Elden Realms 有 DLC 吗", "web_search", {"query": "Elden Realms DLC"}),
    ("how much is Pixel Hollow", "search_games", {"query": "Pixel Hollow"}),
    ("is Pixel Hollow worth buying", "web_search", {"query": "Pixel Hollow review"}),
    ("你们有策略游戏吗", "search_games", {"query": "策略"}),
    ("今年有什么新策略游戏", "web_search", {"query": "新策略游戏 2026"}),
    ("Dragon Tactics 还有库存吗", "search_games", {"query": "Dragon Tactics"}),
    ("Dragon Tactics 出续作了吗", "web_search", {"query": "Dragon Tactics sequel"}),
    # catalog (search_games) vs. own library (lookup_my_orders)
    ("有 RPG 游戏吗", "search_games", {"query": "RPG"}),
    ("我买过 RPG 游戏吗", "lookup_my_orders", {}),
    ("Galaxy Command 卖多少", "search_games", {"query": "Galaxy Command"}),
    ("我买过 Galaxy Command 吗", "lookup_my_orders", {}),
    ("最贵的游戏是哪个", "search_games", {"query": "最贵"}),
    ("我花的最多的一单是哪个", "lookup_my_orders", {}),
]


def build_search_args(rng, slot, filled):
    """search_games always needs `query`; `limit` only when the user implies count."""
    args = {"query": filled["query"]}
    if rng.random() < 0.18:
        args["limit"] = rng.choice([3, 5, 10])
    return args


def fill(rng, template, slot):
    """Fill slot placeholders, returning (utterance, query_for_args)."""
    t = template
    title = rng.choice(TITLES)
    title2 = rng.choice([x for x in TITLES if x != title])
    genre_zh = rng.choice(GENRES_ZH)
    genre_zh2 = rng.choice([g for g in GENRES_ZH if g != genre_zh])
    genre_en = rng.choice(GENRES_EN)
    dev = rng.choice(DEVS)
    price = rng.choice(PRICES)
    order_no = rng.choice(ORDER_NOS)

    t = (t.replace("{title2}", title2).replace("{title}", title)
          .replace("{genre_zh2}", genre_zh2).replace("{genre_zh}", genre_zh)
          .replace("{genre_en}", genre_en).replace("{dev}", dev)
          .replace("{price}", price).replace("{order_no}", order_no))

    # The query the tool should receive — the salient entity, not the whole sentence.
    if slot == "title":
        q = title
    elif slot == "title_pair":
        q = f"{title} {title2}"
    elif slot == "genre_zh":
        q = genre_zh
    elif slot == "genre_pair_zh":
        q = f"{genre_zh} {genre_zh2}"
    elif slot == "genre_en":
        q = genre_en
    elif slot == "dev":
        q = dev
    elif slot == "price":
        q = price
    else:
        q = t  # whole-utterance queries (e.g. "cheapest game you have")
    return t, q, order_no, title


def make_record(user, tool, args):
    """One JSONL row. tool=None → `none` class (plain assistant reply)."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]
    if tool is None:
        msgs.append({"role": "assistant", "content": "none"})
    else:
        msgs.append({"role": "assistant", "tool_calls": [{
            "type": "function",
            "function": {"name": tool,
                         "arguments": json.dumps(args, ensure_ascii=False)},
        }]})
    return {"messages": msgs}


def generate(n_per_class):
    rng = random.Random(SEED)
    seen = set()
    rows = []

    def add(user, tool, args):
        key = (user, tool)
        if user.strip() and key not in seen:
            seen.add(key)
            rows.append(make_record(user, tool, args))
            return True
        return False

    # search_games
    made = 0
    guard = 0
    while made < n_per_class and guard < n_per_class * 120:
        guard += 1
        tpl, slot = rng.choice(SEARCH_TEMPLATES)
        user, q, _, _ = fill(rng, tpl, slot)
        args = {"query": q}
        if rng.random() < 0.18:
            args["limit"] = rng.choice([3, 5, 10])
        made += add(decorate(rng, user), "search_games", args)

    # lookup_my_orders — args usually empty; orderNo only when the user cites one
    made = 0
    guard = 0
    while made < n_per_class and guard < n_per_class * 120:
        guard += 1
        tpl = rng.choice(ORDER_TEMPLATES)
        user, _, order_no, _ = fill(rng, tpl, None)
        args = {"orderNo": order_no} if "SL" in user else {}
        made += add(decorate(rng, user), "lookup_my_orders", args)

    # web_search — the query is the utterance with slots resolved
    made = 0
    guard = 0
    while made < n_per_class and guard < n_per_class * 120:
        guard += 1
        tpl = rng.choice(WEB_TEMPLATES)
        user, _, _, title = fill(rng, tpl, None)
        # Decorate the utterance but keep the tool query clean of filler.
        made += add(decorate(rng, user), "web_search", {"query": user})

    # none
    made = 0
    guard = 0
    while made < n_per_class and guard < n_per_class * 120:
        guard += 1
        tpl = rng.choice(NONE_TEMPLATES)
        user, _, _, _ = fill(rng, tpl, None)
        made += add(decorate(rng, user), None, None)

    # hard boundary pairs — always included
    for user, tool, args in HARD_PAIRS:
        add(user, None if tool == "none" else tool, args)

    rng.shuffle(rows)
    return rows


def label_of(row):
    a = row["messages"][-1]
    return (a["tool_calls"][0]["function"]["name"]
            if "tool_calls" in a else "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300,
                    help="target rows per class before dedup")
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    rows = generate(args.per_class)

    # Stratified split so eval keeps the same class balance.
    rng = random.Random(SEED + 1)
    by_label = {}
    for r in rows:
        by_label.setdefault(label_of(r), []).append(r)
    train, evl = [], []
    for lbl, group in by_label.items():
        rng.shuffle(group)
        cut = max(1, int(len(group) * args.eval_frac))
        evl.extend(group[:cut])
        train.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(evl)

    for name, data in (("train.jsonl", train), ("eval.jsonl", evl)):
        with (HERE / name).open("w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} rows")

    if args.stats:
        print("\nclass balance:")
        for split, data in (("train", train), ("eval", evl)):
            counts = {}
            for r in data:
                counts[label_of(r)] = counts.get(label_of(r), 0) + 1
            total = len(data)
            parts = [f"{k}={v} ({v * 100 // total}%)"
                     for k, v in sorted(counts.items())]
            print(f"  {split:5s} {'  '.join(parts)}")


if __name__ == "__main__":
    main()
