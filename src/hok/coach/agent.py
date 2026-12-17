"""The coach agent: one game state in, at most one short call out.

    uv run hok coach <video_id> --at 6:40          # what the coach says at that game time
    uv run hok coach <video_id> --at 6:40 --dry    # what it would be sent, without calling the model

Every few seconds the coach is given the state of that moment (the short form `hok state
--at` prints), where the player and the enemies were five and ten seconds before, and
what it said in the last two minutes. It answers with one line to say, or with nothing.
It is given nothing from after the moment: a recording is coached the way a live game
would be.

Each call is given every state since the one before it, a line a second, so that it
reads a stretch of the game and not one moment of it.

What it knows about the game is the guide of the player's role (`coach.knowledge`), sent
ahead of everything that changes so the model's prompt cache holds it from call to call.
A call names the cards it rests on, and an id that is not in the guide is dropped.

The model is OpenAI's or Anthropic's, by its name: `gpt-...` goes through the OpenAI SDK
(`OPENAI_API_KEY`), `claude-...` through the Anthropic SDK (`ant auth login`, or
`ANTHROPIC_API_KEY`). Both are told the same thing and held to the same answer.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import time
from dataclasses import dataclass, field

from .. import library
from .. import state as S
from ..schema.state import GameState
from . import knowledge as K

MODEL = "gpt-6.2-sol"  # the user's choice of provider (2026-12-16); of its models the quickest and best grounded on the first games. `--model claude-opus-5-5` for Claude
EFFORT = "low"  # the answer is one line and is wanted within the tick
OPENAI = ("gpt-", "chatgpt-", "o1", "o3", "o4")  # model names that go to OpenAI
MAX_TOKENS = 2000  # the model's thinking counts toward it
TIMEOUT_S = 30.0
EVERY_S = 5.0
SPAN_MAX_S = 60.0  # the longest stretch of states one call is given
MEMORY_S = 120.0  # how far back the coach is told what it said
MEMORY_N = 8
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WITH_FALLBACK = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}  # models whose declined requests the API can re-run on another
PRICE = {  # $ per million tokens: input, output, cache read, cache write. List prices (OpenAI's as read 2026-12-16, Anthropic's as of 2026-11-03), for the estimate shown beside a call
    "gpt-6.3-astra": (8.0, 40.0, 0.40, 10.0),
    "gpt-6.2-sol": (2.0, 10.0, 0.10, 2.5),
    "gpt-6.1-terra": (1.0, 5.0, 0.05, 1.25),
    "gpt-6-luna": (0.10, 0.50, 0.01, 0.125),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-fable-5-2": (8.0, 40.0, 0.20, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

ANSWER = {
    "type": "object",
    "properties": {
        "read": {"type": "string", "description": "一句话：这一刻局面里最要紧的是什么。给玩家赛后看，不朗读。"},
        "speak": {"type": "boolean", "description": "现在要不要提醒玩家。没有新情况就是 false。"},
        "call": {"type": "string", "description": "提醒的那句话，不超过 20 个字，说做什么。speak 为 false 时是空字符串。"},
        "urgency": {"type": "string", "enum": ["now", "soon", "info"], "description": "now：马上要做；soon：接下来十几秒；info：知道就行。"},
        "cards": {"type": "array", "items": {"type": "string"}, "description": "这句提醒依据的知识库卡片编号。只凭战局事实的提醒留空。"},
    },
    "required": ["read", "speak", "call", "urgency", "cards"],
    "additionalProperties": False,
}

RULES = """你是《王者荣耀》的实时教练。玩家正在打一局游戏，你每隔几秒收到这几秒里每一秒的战局（从他屏幕上读出来的 JSON，一行一秒），决定现在要不要提醒他一句。

# 怎么说

玩家在操作，只能扫一眼或者听一句。所以：

- 提醒是一句能立刻照做的话，不超过 20 个字，说做什么，不解释原因。原因写在 read 里，那是给他赛后看的。
- 大多数时候不该开口。局面没有新变化，或者你刚说过同一件事，就 speak=false。平均十几二十秒一句是合适的密度：说得太密，玩家会开始无视你。
- 值得开口的时候，是局面里出现了他该应对的变化：敌人消失了或者出现在附近、有人阵亡或复活让双方人数变了、塔或野怪的状态变了、河道大怪快刷新了、兵线到了适合做某件事的位置。
- "你之前的提醒"里已经说过的事，局面没变就不要再说。

# 依据什么

下面的知识库是职业教练教学视频里的话整理成的卡片，一行一条，方括号里是卡片编号。

- 打法上的建议要来自知识库。用了哪张卡，就把它的编号写进 cards。挑和这一刻最对得上的，一般一到两张。
- 只陈述战局事实的提醒可以不引卡片，cards 留空。比如"敌方打野 20 秒没露面"、"下河道大怪 10 秒后刷新"。
- 知识库没讲到、战局里也看不出来的事，不要说。宁可沉默，也不要给一句听起来对、其实没有依据的话。

# 战局里没有的东西

读取器只读了小地图和几个数字。下面这些你都不知道，不要假设，也不要据此给建议：

- 任何人的血量、蓝量、等级、装备、技能有没有好
- 谁杀了谁（只知道哪一方拿了人头，以及是不是玩家自己）
- 草丛里、视野外发生的事

# 战局 JSON 怎么读

- pos 是 [x, y]，小地图上的位置，0 到 1。我方基地在 (0, 0)，敌方基地在 (1, 1)。中路沿对角线；上路（top）沿左边再沿上边，下路（bot）沿下边再沿右边；河道是从 (0, 1) 到 (1, 0) 的斜线。
- top 和 bot 只是小地图上的上下。哪条是对抗路、哪条是发育路，战局里没有写，要看我方谁在哪条路对线（射手和辅助一般在发育路，战士和坦克一般在对抗路）。暴君在发育路一侧的河道，主宰在对抗路一侧。看不出来的时候，就说"上路""下路""上河道""下河道"。
- zone 是这个位置的名字。near_ally_mid_1 是我方中路一塔旁边（1 是外塔，2 是二塔，3 是高地塔，base 是水晶）；near_enemy_buff_top 是敌方靠上路一侧的 buff 旁边（camp 是小野怪，buff 是红蓝 buff 之一，分不清红蓝）；mid_lane 是在中路兵线上；own_side_top、enemy_side_bot 是某一方半场靠上或靠下的一侧（野区或线旁）；river_top、river_bot 是河道的上半和下半。
- unseen_s：这个英雄已经这么多秒没在小地图上出现了，pos 是最后看见他的地方。没有 unseen_s 就是现在看得见。pos 是 null 表示这局还没见过他。
- dead 为 true：这个英雄阵亡了（游戏自己在小地图旁边的头像栏里显示的），respawn_in_s 是还有几秒复活，数字没读出来时没有这一项。阵亡的英雄不在地图上，他不是"消失"，也不是"位置不明"：数双方人数、判断某个敌人会不会来的时候，要把他去掉，直到他复活。
- dead 的英雄带 sure: false：那一方有一个人阵亡是确定的（人数是准的），但是不是这个英雄没有把握（阵亡头像是灰的，认不太准）。这时候按人数说话，不要把话建立在"偏偏是他死了"上。
- revived_s：这个英雄复活了这么多秒，之后还没在小地图上出现过。他是从自己的基地出发的。
- 有 unseen_s、没有 dead 的敌人，才是活着但看不见的。
- alive_count 是双方现在活着的人数（一局是五打五）。某一行没有 alive_count，是那一秒没读到头像栏（被大地图、传送画面之类挡住了，或者这一局根本没读阵亡信息）：按最近有 alive_count 的那一行来看；这几秒里一行都没有，别人是死是活就是不知道，不要猜。
- me 是玩家自己。gold 是手上没花的金币，kda 是 [击杀, 死亡, 助攻]。alive 为 false 时 respawn_in_s 是还有几秒复活。
- towers_down 是已经倒了的塔，towers_low 是血量低的塔。
- camps_up 是现在在场的野怪；camps_back_in_s 是小地图上显示了刷新倒计时的野怪，还有几秒刷新。没列出来的野怪是被打掉了，或者看不清。
- river 是两个河道大怪：alive 在场，away 不在，"in 20 s" 是 20 秒后刷新。
- lanes 是三条兵线。front 是两边小兵交战的位置，0 是我方基地，1 是敌方基地，0.5 左右是河道；大于 0.5 是我方兵线压过去了。ally_groups 和 enemy_groups 是小地图上看到的兵团数，读数偏少。某条路没有列出来，是这几秒没看到那条路上的兵。
- cooldowns_s 是玩家自己技能栏上正在转的倒计时，不知道分别是哪个技能。
- last_minute 是最近一分钟发生的事，带游戏时间。
- minimap_shown 为 false 时小地图被挡住了（回城界面、阵亡画面、计分板），位置都是旧的。

# 这几秒怎么看

每次给你的是上一次到现在这段时间里每一秒的战局，一行一秒，从早到晚，最后一行是现在。

- 把几行连起来看：玩家和每个敌人在往哪边走、谁刚消失谁刚出现、兵线在往哪边推、倒计时走到了哪。
- 提醒针对的是现在，也就是最后一行。前面几行用来看趋势，不要去提醒几秒前已经过去的事。
- 某个读数只在一行里出现、前后几行都对不上（比如一个英雄的位置跳到很远又跳回来），多半是读错了，不要据此提醒。
- last_minute 只写在最后一行。

# 回答

用给定的 JSON 格式回答。read 写这一刻最要紧的一件事；不提醒时 call 是空字符串。

# 知识库

"""


def provider(model: str) -> str:
    return "openai" if model.startswith(OPENAI) else "anthropic"


def signed_in(model: str) -> bool:
    """Whether a way to sign the model's calls can be seen, without making one."""
    from pathlib import Path

    if provider(model) == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")) or (Path.home() / ".config" / "anthropic").is_dir()


def sign_in(model: str) -> str:
    """How to sign in for a model, in the player's words."""
    if provider(model) == "openai":
        return "设置环境变量 OPENAI_API_KEY，然后重启 hok serve。"
    return "在终端运行 ant auth login（没有 ant 先 brew install anthropics/tap/ant），或者设置 ANTHROPIC_API_KEY，然后重启 hok serve。"


def clock(g: float) -> str:
    return f"{int(g // 60)}:{int(g % 60):02d}"


@dataclass
class Said:
    """One thing the coach said, and the game time it said it at."""

    g: float
    call: str


@dataclass
class Game:
    """One recorded game as the coach meets it: who plays what, and the state of every second."""

    video_id: str
    role: str | None
    hero: str | None
    allies: list[str]
    enemies: list[str]
    states: list[dict]  # {"t": video seconds, "g": game seconds, "m": match, "s": the short form}
    times: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.times = [x["t"] for x in self.states]

    def at(self, t: float) -> int | None:
        """The last state at or before video time `t`."""
        i = bisect.bisect_right(self.times, t) - 1
        return i if i >= 0 else None

    def since(self, i: int, t: float) -> int:
        """The first state after video time `t` that is read together with state `i`: of the same match, and no more than `SPAN_MAX_S` of them."""
        j = min(i, max(bisect.bisect_right(self.times, t), bisect.bisect_right(self.times, self.times[i] - SPAN_MAX_S)))
        while self.states[j]["m"] != self.states[i]["m"]:
            j += 1
        return j

    def at_game(self, g: float) -> int | None:
        """The last state at or before game time `g` (of the first match that reaches it)."""
        got = [i for i, x in enumerate(self.states) if x["g"] <= g and x["m"] == self.states[0]["m"]]
        return got[-1] if got else None


def guess_role(video_id: str, hero: str | None) -> str | None:
    """The role the video is tagged with; else the role the player's own list (kb/player.yaml) has the hero under."""
    import yaml

    from ..paths import ROOT

    role = library.load(video_id).role
    if role:
        return role
    mine = ROOT / "kb" / "player.yaml"
    pools = (yaml.safe_load(mine.read_text()) or {}).get("heroes") or {} if mine.exists() else {}
    return next((r for r, names in pools.items() if hero and hero in (names or [])), None)


def load(video_id: str, role: str | None = None) -> Game:
    """A video's `state.jsonl` as a game to coach."""
    path = library.video_dir(video_id) / S.STORE
    if not path.exists():
        raise FileNotFoundError(f"{video_id}: no {S.STORE}; run `hok state {video_id}` first")
    states = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = GameState.model_validate_json(line)
        states.append({"t": s.video_time_s, "g": s.game_time_s.v or 0.0, "m": s.match_id, "s": S.brief(s)})
    if not states:
        raise ValueError(f"{video_id}: {S.STORE} holds no state")
    first = states[0]["s"]
    hero = (first.get("me") or {}).get("hero")
    return Game(video_id, role or guess_role(video_id, hero), hero, [h["hero"] for h in first["allies"]], [h["hero"] for h in first["enemies"]], states)


def turn(game: Game, i: int, said: list[Said], since_t: float | None = None) -> str:
    """What the coach is told at state `i`: the match, what it said lately, and every state after video time `since_t` up to this one (by default the last `EVERY_S`). Nothing from later."""
    now = game.states[i]
    g = now["g"]
    first = game.since(i, now["t"] - EVERY_S if since_t is None else since_t)
    role = K.ROLE_NAME.get(game.role or "", "位置未知")
    lines = [f"对局：玩家用{game.hero or '未知英雄'}（{role}）。我方：{'、'.join([*game.allies, game.hero or ''])}。敌方：{'、'.join(game.enemies)}。", ""]
    lately = [x for x in said if g - MEMORY_S <= x.g < g][-MEMORY_N:]
    if lately:
        lines += ["你之前的提醒："] + [f"- {clock(x.g)} {x.call}" for x in lately] + [f"（上一句是 {g - lately[-1].g:.0f} 秒前说的）", ""]
    else:
        lines += ["你之前的提醒：最近两分钟没有。", ""]
    lines.append(f"游戏时间 {clock(game.states[first]['g'])} 到 {clock(g)} 每一秒的战局（{i - first + 1} 行，最后一行是现在）：")
    for k in range(first, i + 1):  # the events of the last minute are the same list from row to row: once, on the last
        row = game.states[k]["s"]
        lines.append(json.dumps(row if k == i else {a: b for a, b in row.items() if a != "last_minute"}, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines)


class Coach:
    """Asks the model. One of these serves every game; what was said in a game is kept by the caller."""

    def __init__(self, client=None, model: str = MODEL, effort: str = EFFORT):
        self.client = client
        self.model = model
        self.effort = effort
        self.provider = provider(model)

    def _client(self):
        if self.client is None:  # made here: nothing but a call to the model needs the SDK or the credentials
            if self.provider == "openai":
                import openai

                self.client = openai.OpenAI(timeout=TIMEOUT_S, max_retries=1)  # OPENAI_API_KEY
            else:
                import anthropic

                self.client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)  # the environment, or `ant auth login`
        return self.client

    def parts(self, game: Game, i: int, said: list[Said], since_t: float | None = None) -> tuple[str, str]:
        """What the model is told at state `i`: the rules and the guide, the same all game, then the states since video time `since_t`."""
        guide, _ = K.digest(game.role or K.GENERAL, game.hero)
        return RULES + guide, turn(game, i, said, since_t)

    def request(self, game: Game, i: int, said: list[Said], since_t: float | None = None) -> dict:
        """The call to the model for state `i`, as its SDK takes it. What never changes within a game comes first."""
        fixed, now = self.parts(game, i, said, since_t)
        if self.provider == "openai":
            return {
                "model": self.model,
                # the rules and guide as the first message, not as `instructions`: from GPT-6.2 on those are put after the input, where nothing is cached
                "input": [{"role": "developer", "content": [{"type": "input_text", "text": fixed, "prompt_cache_breakpoint": {"mode": "explicit"}}]}, {"role": "user", "content": now}],
                "prompt_cache_options": {"mode": "explicit"},  # the cache ends with the guide: the states of the moment are never asked for again, so they are not written to it
                "reasoning": {"effort": self.effort},
                "text": {"format": {"type": "json_schema", "name": "coach_call", "schema": ANSWER, "strict": True}},
                "max_output_tokens": MAX_TOKENS,
                "store": False,  # nothing of the game is kept on their side beyond the call
                "prompt_cache_key": "hok-" + hashlib.sha1(fixed.encode()).hexdigest()[:16],  # separate accounting for each guide
            }
        req: dict = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": [{"type": "text", "text": fixed, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": now}],
            "output_config": {"effort": "low" if self.effort == "none" else self.effort, "format": {"type": "json_schema", "schema": ANSWER}},
        }
        if self.model in WITH_FALLBACK:  # a declined request is run again on the model Anthropic recommends, inside the same call
            req |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        return req

    def _send(self, req: dict) -> dict:
        """One call: the answer's text, who answered, what it used, and why it stopped when that was not the end of the answer."""
        if self.provider == "openai":
            resp = self._client().responses.create(**req)
            u = resp.usage
            d = u.input_tokens_details if u else None
            cached, wrote = (getattr(d, "cached_tokens", 0) or 0), (getattr(d, "cache_write_tokens", 0) or 0)  # both are counted inside input_tokens
            usage = {"input": (u.input_tokens if u else 0) - cached - wrote, "cache_read": cached, "cache_write": wrote, "output": u.output_tokens if u else 0}
            refused = any(getattr(c, "type", "") == "refusal" for item in resp.output if item.type == "message" for c in item.content)
            cut = resp.status == "incomplete"
            return {"text": resp.output_text, "model": resp.model, "usage": usage, "stopped": "refusal" if refused else "max_tokens" if cut else None}
        resp = self._client().beta.messages.create(**req)
        u = resp.usage
        usage = {"input": u.input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0, "output": u.output_tokens or 0}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return {"text": text, "model": resp.model, "usage": usage, "stopped": resp.stop_reason if resp.stop_reason in ("refusal", "max_tokens") else None}

    def tick(self, game: Game, t: float, said: list[Said], span_s: float = EVERY_S) -> dict:
        """What the coach says at video time `t`, from every state of the `span_s` before it. `said` gains the call when there is one."""
        i = game.at(t)
        if i is None:
            return {"t": t, "error": "no_state", "message": "这一刻视频里还没有对局"}
        now = game.states[i]
        since_t = t - min(max(span_s, 1.0), SPAN_MAX_S)
        first = game.states[game.since(i, since_t)]
        out: dict = {"t": now["t"], "g": now["g"], "clock": clock(now["g"]), "model": self.model, "span": {"states": i - game.since(i, since_t) + 1, "from_t": first["t"], "from_clock": clock(first["g"])}}
        said[:] = [x for x in said if x.g < now["g"]]  # after a jump back, what was said later was not said yet
        started = time.monotonic()
        try:
            got = self._send(self.request(game, i, said, since_t))
        except Exception as e:  # noqa: BLE001  every failure becomes a line in the coach's column, never a dead page
            return out | _failure(e, self.model) | {"latency_s": round(time.monotonic() - started, 2)}
        out["latency_s"] = round(time.monotonic() - started, 2)
        out["model"] = got["model"]
        usage = out["usage"] = got["usage"]
        p = PRICE.get(self.model)
        out["cost_usd"] = round((usage["input"] * p[0] + usage["output"] * p[1] + usage["cache_read"] * p[2] + usage["cache_write"] * p[3]) / 1e6, 5) if p else None
        if got["stopped"] == "refusal":
            return out | {"error": "refusal", "message": "模型拒绝了这一次请求"}
        try:
            a = json.loads(got["text"])
            call = str(a["call"]).strip()
            speak = bool(a["speak"]) and bool(call)
            cited = [str(c).strip().strip("[]") for c in a["cards"]]
        except (ValueError, KeyError, TypeError):
            return out | {"error": "bad_answer", "message": "模型的回答读不出来" + ("（输出被截断）" if got["stopped"] == "max_tokens" else "")}
        _, index = K.digest(game.role or K.GENERAL, game.hero)
        out |= {
            "speak": speak,
            "call": call if speak else "",
            "read": str(a.get("read", "")).strip(),
            "urgency": a.get("urgency") if a.get("urgency") in ("now", "soon", "info") else "info",
            "cards": [K.shown(index[c]) for c in dict.fromkeys(cited) if c in index],
            "unknown_cards": [c for c in dict.fromkeys(cited) if c not in index],
        }
        if speak:
            said.append(Said(now["g"], call))
        return out


def _failure(e: Exception, model: str) -> dict:
    """An error from either SDK in the player's words. The two name their errors alike."""
    kind, text = type(e).__name__, str(e)
    who = "OpenAI" if provider(model) == "openai" else "Claude"
    if kind == "AuthenticationError" or (kind in ("TypeError", "OpenAIError") and ("authentication" in text or "api_key" in text)):
        return {"error": "auth", "message": f"没有可用的 {who} API 登录。{sign_in(model)}"}
    if "credit balance" in text or "insufficient_quota" in text:
        return {"error": "credits", "message": f"{who} API 账户余额不足，这次没有调用成功。"}
    if kind == "RateLimitError":
        return {"error": "rate_limit", "message": "调用太频繁，被限流了。把间隔调大一点。"}
    if kind == "APITimeoutError":
        return {"error": "timeout", "message": f"模型 {TIMEOUT_S:.0f} 秒内没有答复。"}
    if kind == "APIConnectionError":
        return {"error": "network", "message": f"连不上 {who} API，检查网络。"}
    if hasattr(e, "status_code"):
        return {"error": "api", "message": f"{who} API 返回错误 {e.status_code}：{text[:200]}"}
    return {"error": "internal", "message": f"{kind}: {text[:200]}"}
