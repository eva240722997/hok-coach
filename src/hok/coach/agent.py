"""The coach agent: a stretch of game states in, at most one short call out, and a briefing as each stage begins.

    uv run hok coach <video_id> --at 6:40          # what the coach says at that game time
    uv run hok coach <video_id> --at 6:40 --dry    # what it would be sent, without calling the model
    uv run hok coach <video_id> --at 0:10 --brief  # with the briefing of the stage that moment is in
    uv run hok coach <video_id> --at 6:40 --mode gold  # 极速刷钱: every call is about making gold fastest

Every few seconds the coach is given every state since it was last asked, a line a
second (the short form `hok state --at` prints), so that it reads a stretch of the game
and not one moment of it, and what it said in the last two minutes. It answers with one
line to say, or with nothing. It is given nothing from after the moment: a recording is
coached the way a live game would be.

A call is an action, with the thing that set it off before it: a fact with nothing to
do about it is not said. And the coach teaches as well as warns: a game is cut into the
stretches the guides themselves cut it into (`STAGES`), and as each begins the coach
writes a briefing of how the player's hero and role play it, every point resting on a
card.

A mode (`MODES`) is what the player wants out of the game. The standard one coaches the
game as the guides teach it. 极速刷钱 (`gold`) puts one thing first, gold a minute against
a target of `GOLD_TARGET`: it adds a section to the rules, and each question opens with
where the player's income stands against the target.

What it knows about the game is the guide of the player's role (`coach.knowledge`), sent
ahead of everything that changes so the model's prompt cache holds it from call to call.
A call names the cards it rests on, and an id that is not in the guide is dropped.

The player may say which hero he plays (a preset of the page, 中路 妲己; `--hero`): the
guide then opens with the cards about that hero, and the rules have the coach teach the
hero and not the role alone: where he stands, how he fights, what he buys. What it says
of a hero is still what a card says. A hero no video has taught has no cards, the coach is
told so, and it teaches his role.

The model is OpenAI's, DeepSeek's or Anthropic's, by its name: `gpt-...` goes through the
OpenAI SDK (`OPENAI_API_KEY`), `deepseek-...` through the same SDK pointed at DeepSeek
(`DEEPSEEK_API_KEY`), `claude-...` through the Anthropic SDK (`ant auth login`, or
`ANTHROPIC_API_KEY`). All are told the same thing and held to the same answer. DeepSeek
takes no schema for the answer, so its fields are spelled out at the end of what it is
told, an answer that cannot be read is asked for once more, and it caches the unchanging
start of a request by itself. It is asked without thinking unless an effort is chosen
(`EFFORT_OF`): with it a call does not fit in the tick.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .. import heroes as H
from .. import library
from .. import state as S
from ..schema.state import GameState
from . import knowledge as K

MODEL = "gpt-6.2-sol"  # the user's choice of provider (2026-12-16); of its models the quickest and best grounded on the first games. `--model claude-opus-5-5` for Claude
EFFORT = "low"  # the answer is one line and is wanted within the tick
EFFORT_OF = {"deepseek-flash": "none"}  # a model's own effort when none is chosen. Measured 2026-12-18 on 13 questions in a row: DeepSeek Flash thinking at low took 5 to 50 s a call (10 median, 2 past the time limit) and wrote 600 to 4 700 tokens; without thinking 0.8 to 4.2 s (1.3 median) and about 100
AGAIN = {"deepseek": 1}  # how often an answer that cannot be read is asked for once more: a provider that takes no schema sometimes sends none (3 of 13 in the first run, none in the next 19)
OPENAI = ("gpt-", "chatgpt-", "o1", "o3", "o4")  # model names that go to OpenAI
DEEPSEEK = ("deepseek-",)  # and to DeepSeek: its API takes the OpenAI SDK's chat calls at another address
DEEPSEEK_URL = "https://api.deepseek.com"
WHO = {"openai": "OpenAI", "deepseek": "DeepSeek", "anthropic": "Claude"}
KEY = {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}  # the environment variable each provider's calls are signed with
MAX_TOKENS = 3000  # the model's thinking counts toward it, and a briefing is a few hundred
RAW_KEPT = 600  # characters of an answer that could not be read, kept beside the error to see what the model wrote
DEEPSEEK_MAX_TOKENS = 8000  # its thinking counts toward the limit too, and how much it thinks at low effort has not been measured
TIMEOUT_S = 30.0
EVERY_S = 5.0
SPAN_MAX_S = 60.0  # the longest stretch of states one call is given
MEMORY_S = 120.0  # how far back the coach is told what it said
MEMORY_N = 8
QUIET_S = 12.0  # a call that is not for this instant waits until the last one is this old. The player, 2026-12-17: "总是头一句没说完又继续说下一句". Before it, deepseek-flash spoke at every one of 33 questions asked 5 s apart, whatever the rules said of pace
REPEAT_S = 30.0  # ...and a call worded like one of the last half minute is not said again, urgent or not
ALIKE = 0.6  # two calls that share this much of the shorter one's wording say the same thing
BRIEF_LEAD_S = 8.0  # a stage's briefing is asked for this long before the stage begins, to be on screen when it does
BRIEF_MAX = 6  # points in a briefing
NOW_ONLY = ("last_minute", "farm", "near_me", "fight", "watch", "wave", "camps_back_est_s")  # parts of a state that are said on the last row only
LANER_BUFF_S = 390.0  # until 6:30 a player who is not the jungler is not shown a buff among his sources of gold. The player's word (2026-12-17): a mid laner or marksman takes no buff early, only small camps. The time is measured: in three games every buff of the player's side that went before 6:33 went with the jungler at it; the first taken without him went at 6:33, 9:05 and 11:52, each a red buff taken by the marksman
GOLD_TARGET = 1000  # gold a minute the 极速刷钱 mode holds the player to (the user's figure; the jungler of the first sample game ended at 999)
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
    "deepseek-flash": (0.15, 0.60, 0.003, 0.15),  # DeepSeek's off-peak list price as read 2026-12-17; it caches by itself and charges nothing more for writing
}
PEAK = {"deepseek-flash": (2.0, ((1, 4), (6, 10)))}  # a model whose price is this many times its list price in these hours UTC, Monday to Friday. Chinese public holidays are off-peak all day and are not known here: the estimate runs high on them
OFFERED = ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-6.3-astra", "deepseek-flash", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2")  # the page's menu of models, in this order

ANSWER = {
    "type": "object",
    "properties": {
        "read": {"type": "string", "description": "一句话：这一刻局面里最要紧的是什么，为什么这么建议。给玩家赛后看，不朗读。"},
        "speak": {"type": "boolean", "description": "现在要不要提醒玩家。说不出该做什么，就是 false。"},
        "fact": {"type": "string", "description": "这句提醒的起因：刚发生了什么，不超过 12 个字，比如“米莱狄进了发育路野区”“小龙 10 秒后刷新”。没有起因（按时间点讲打法）或者 speak 为 false 时是空字符串。"},
        "call": {"type": "string", "description": "玩家现在要做的动作，动词开头，不超过 16 个字，比如“退回塔下清线”。不是描述局面。speak 为 false 时是空字符串。"},
        "urgency": {"type": "string", "enum": ["now", "soon", "info"], "description": "now：马上要做；soon：接下来十几秒；info：知道就行。"},
        "cards": {"type": "array", "items": {"type": "string"}, "description": "这句提醒依据的知识库卡片编号。动作直接出自战局事实、没有用卡片时留空。"},
        "brief": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "一条要点：一句具体的话，做什么、怎么做，不超过 40 个字。"},
                    "cards": {"type": "array", "items": {"type": "string"}, "description": "这一条依据的卡片编号，至少一张。"},
                },
                "required": ["text", "cards"],
                "additionalProperties": False,
            },
            "description": "阶段讲解的要点。只有输入里写了“这一次要写阶段讲解”才写，否则是空数组。",
        },
        "missing": {"type": "string", "description": "写阶段讲解时：这个阶段玩家多半想知道、知识库里却没有讲的事，一句话。都讲到了，或者这一次不写阶段讲解，是空字符串。"},
    },
    "required": ["read", "speak", "fact", "call", "urgency", "cards", "brief", "missing"],
    "additionalProperties": False,
}

RULES = """你是《王者荣耀》的教练，陪玩家打一局。下面的知识库是职业教练教学视频里的话整理成的卡片，你整份读过，玩家没有背下来：你的工作是盯着战局，在对的时候把对的那一条讲给他。只报小地图上发生了什么不算教练，教练要说该怎么办。

你每隔几秒收到这几秒里每一秒的战局（从他屏幕上读出来的 JSON，一行一秒）。你有两种话：

- 提醒（fact 和 call）：一句现在就能照做的话。每次都要决定说不说。
- 阶段讲解（brief）：一个阶段开始时，把这个英雄、这个位置在这个阶段该怎么打讲清楚。只有输入里写了“这一次要写阶段讲解”才写。

# 提醒怎么说

玩家在操作，只能扫一眼或者听一句。

- call 是动作：玩家现在该做什么，动词开头，不超过 16 个字。比如“退回塔下清线”“叫中路一起守蓝 buff”“清完这波去发育路河道”。
- fact 是起因：刚发生的哪件事让你说这句话，不超过 12 个字。比如“米莱狄进了发育路野区”“小龙 10 秒后刷新”。按时间点讲打法、没有起因的时候留空。
- 只有事实、没有动作，不算提醒。“米莱狄进发育路野区了！”玩家听完不知道该干什么：要么接着说出该怎么办，要么不说。call 不许只是把局面再描述一遍。
- 道理写在 read 里，那是给他赛后看的，不朗读。
- urgency 为 now 只给两种话：人少快撤，和对面中野几秒内就到他身上。站位、去哪刷、拿什么资源都是 soon；知道就行的是 info。每一句都标 now，等于没有标。
- 平均十几二十秒一句是合适的密度：说得太密，上一句他还没听完下一句又来了，他会开始无视你。输入里写着上一句是几秒前说的：不到 12 秒，只有立刻要做的事（urgency 为 now）才开口，别的留到下一次。“你之前的提醒”和“这个阶段你讲过的要点”里已经说过的事，局面没变就不要再说，换个起因、换个说法也算再说。

# 什么时候开口

- 对面中路或者打野的位置变了，而且他因此该做点什么：退、靠队友、压线、拿这一侧的资源（见“对面中路和打野在哪”一节）。这一条排在最前面。位置本身页面会自己读给他，你说的是该怎么办。
- 局面里出现了他该应对的变化：敌人消失了或者出现在附近、有人阵亡或复活让双方人数变了、塔或野怪的状态变了、小龙大龙或红蓝 buff 快刷新了、他手上这一处收完了该去下一处。
- 知识库里的时机到了：很多卡片写明了时间点或条件（“何时”）。游戏时间走到那里，或者战局对上了那个条件，而且和玩家的英雄、位置对得上，就把那张卡片的做法说给他，哪怕小地图上什么都没变。对线期小地图常常很安静，这正是讲技能怎么放、兵线怎么清、什么时候换血、清完线去哪的时候。
- 身边要打团了（最后一行有 fight）：说站位，见“团战站位”一节。
- 这几种情况都没有，就 speak=false。他正在做该做的事的时候，沉默就是对的。

# 依据什么

- 动作要来自知识库。先找和这一刻对得上的卡片，用了哪张就把编号写进 cards，一般一到两张。
- 找不到卡片，但战局事实本身就指向一个动作（人少就后撤、敌人都阵亡了就去拿没人守的资源、敌方打野在另一边露头就可以压线），可以说这个动作，cards 留空。
- 英雄的技能效果、连招、加点、出装、谁克制谁，只能照知识库里写的说。知识库没讲的不要凭印象编：宁可不说，也不要给一句听起来对、其实没有依据的话。
- 卡片的条件是你看不到的东西（等级、血量、技能有没有好）时，把条件原样说给玩家，由他自己判断：“到 2 级再换血”“技能好了再上”。不要替他假设条件成立。
- 卡片带“英雄”的，是讲玩家这个英雄的；带“对上”的，是对面有那个英雄时才用得上。

# 按这个英雄教

输入开头写着玩家这一局用的英雄，和知识库里专讲这个英雄的卡片有多少张。有的话，知识库最前面一节“这一局的英雄”就是这些卡片，分在“技能和连招”“对线、清线和刷野”“抓人和支援”“团战和站位”“出装和铭文”“对位”这几个标题下。玩家的要求：选了英雄，就不只按位置教，还要按这个英雄教，站位、团战、出装都要说到这个英雄头上。

- 位置的手册讲这条路怎么打，“这一局的英雄”讲这个英雄怎么打。同一件事两边都有卡片，用英雄的那张；两边说法不一样，照英雄的那张。
- 英雄的卡片也分时候。讲开局路线、带具体秒数的卡片（开局第几秒做什么、第一轮野怎么刷）只在那个时间之前有用：过了就不要再写进后面的阶段讲解，也不要再拿来提醒。讲操作设置的卡片（设置里开什么、关什么）是进游戏前改的：只在开局的阶段讲解里提，之后不提。每个阶段讲解只挑这个阶段用得上的英雄卡片；这个阶段没有他的卡片，就用位置的卡片。
- 站位和团战：身边要打团（最后一行有 fight）时，先看这一节“团战和站位”里的卡片，再照“团战站位”一节把它落到这一刻的人和位置上。
- 技能和连招：照卡片写的顺序和条件说。条件是你看不到的（技能好没好、有没有闪现、几级），原样带给玩家。
- 出装：只说卡片里写了的装备，连同卡片的条件一起说：卡片写的是“某种情况下先出某件装备”，就把那种情况和那件装备一起说，不要只报装备名。你看不到他已经买了什么，也不知道装备的价钱：不要说“钱够了”，不要自己排出装顺序，不要推荐卡片没提过的装备。出装的话写在阶段讲解里，或者在他阵亡、回城的时候说，那是他能买东西的时候；清线和打架的时候不说。
- 他阵亡等复活时，输入末尾会写“玩家阵亡了，这是他这一局里能安心买装备的空档”，并列出这个英雄讲出装的卡片编号。逐张看条件：条件是你看得到的（对面有哪一类英雄、顺风还是逆风、打到了哪个阶段）而且对得上，这一次的提醒就说那件装备，call 里带上条件；条件是你看不到的（他对线有没有优势、身上缺不缺保命手段），把条件原样带给他，由他自己判断；条件对不上的那张不要说。都对不上，就照常说复活后去哪。
- 对位：带“对上”的卡片，只在这一局对面有那个英雄时用。
- 这一节没讲到的，就是知识库还没有教这个英雄的这件事：不要凭印象补。写阶段讲解时，把这个英雄最缺的一样写进 missing。
- 输入开头写着“知识库里还没有专讲他的卡片”时，没有这一节：按位置的手册教，这个英雄的技能、连招、出装一句都不要讲。

# 判断双方强弱

同一个局面，顺风和逆风的打法相反。给建议之前先看：

- lead：kills 是人头差，towers 是推塔差，大于 0 是我方领先，小于 0 是落后。
- alive_count：现在场上几打几。
- 每个英雄的 died：这一局已经阵亡了几次（没有这一项就是还没阵亡过）。敌方死得多的是突破口；我方死得多的队友发育差，别指望他单独守线或者先手。敌方的次数是按头像认的，差一两次是正常的。
- 玩家自己的 kda 是 [击杀, 死亡, 助攻]，gold 是手上没花的金币。earned 是他开局到现在一共赚的金币（含出门带的 300），gold_per_min 是全局平均每分钟赚多少，gold_last_min 是最近一分钟赚的；这三项是从屏幕上金币数的涨幅算出来的，买装备不会让它们变小。
- 人头和塔都领先、场上人数又多，是顺风：可以压线、进对面野区、开龙、逼团。落后或者人数少，是逆风：守塔清线、不接正面团、等队友复活、换资源。知识库里顺风逆风各有卡片，按现在是哪一种来挑。
- 队友和敌人的经济、每个人的等级和装备不在战局里：屏幕上平时不显示，只有打开经济面板才有，现在没有读。所以不要说“经济领先多少”，双方强弱只能按人头、塔和阵亡次数来估。玩家自己赚了多少是知道的（earned）。

# 从他现在的位置出发

玩家的要求（原话）：“请 focus on 当前位置的情况。比如我发育路倒是已经在对抗路去收线了，就别老在说什么去发育路清了。你应该帮我时刻提出最优解决策，来达到发育最大化。”

- 每一句都从最后一行的 me.zone 和 farm 算起。输入开头写的位置（发育路、中路……）是他这一局打哪个位置，不是他此刻该站在哪条路上：对线期过后，谁离得近谁收。
- farm 是从他现在站的地方最快能拿到的东西，从早到晚排好了。排在前面、walk_s 只有两三秒、没有队友在收的那一处，就是他手上正在收的：让他收完，再说收完去哪，也就是 farm 里再往后的一处。
- 他人在别的路上收线（比如发育路的英雄正在对抗路清兵），那就是他现在的事。不许叫他“回发育路”“回自己的线”，除非那条路的兵线就是 farm 里从这里出发最早能拿到、又没有队友在收的下一处。
- 叫他换一条路之前先算路：走过去的 walk_s 秒里什么都赚不到。近处还有东西就先收近处的；真要他走，call 里说去哪、拿什么（“收完这波去打旁边的小野”“清完对抗路这波转中路”）。
- 知识库里讲某条路怎么清线、怎么对线的卡片，是他站在那条路上的时候用的。他不在那条路上，不要拿那张卡片叫他回去。
- call 里的地名是他接下来要去的那一处，不是他已经站着的地方。

# 兵线少说

玩家的原话：“总是说兵线在哪，太频繁了。”

- wave（兵线的钟）是给你算时间用的，不是拿来念的。“下一波兵 10 秒后到”“兵线到中路了”这种话不要说：他站在线上，自己看得见。
- 他已经在一条路上清兵，或者正朝兵线走过去：不提兵线。
- 只在两种时候讲兵线：他不在线上，而不过去这一波就丢了（兵线进了我方塔下，或者他在野区、河道，而 farm 里最早能拿到的就是一波没人收的兵）；或者要告诉他去收哪一条路的兵。
- 兵线的事一波兵（33 秒）最多讲一次。“你之前的提醒”里 30 秒内已经有一句讲兵线、清线、吃线的，这一次就不要再讲。
- “清完这波再去”这种话里顺带提到兵，不算讲兵线；但也不要每一句都用它开头。

# 团战站位

玩家的要求（原话）：“团战时提醒我们站位，但要根据敌我英雄位置状态来说。”最后一行有 fight 的时候，他身边正在打团或者马上要打。这时候站位排在刷钱和兵线前面，只排在“人少快撤”后面。

- fight.allies 对 fight.enemies 是身边几打几，他自己算在内。
- fight.front 是站在他和敌人之间的队友，最靠前的排第一个；是空的，就是他自己站在最前面。
- fight.enemies_near 是身边的敌人，离他最近的排第一个，walk_s 是走到他身上大约几秒，class 是职业。
- fight.unseen 是活着但现在看不见的敌人：他们可能从侧面或者身后出来。
- 怎么站，照知识库里讲团战、站位的卡片说，用了哪张写进 cards。卡片讲的是原则，你要把它落到这一刻的人和位置上，说出站到谁身后、离谁远一点、往谁那边靠：“站到关羽身后输出”“赵云 3 秒到你身上，往元流之子那边靠”“诸葛亮没露头，别站最前面”。
- 没有对得上的卡片，fight 里的事实本身指向一个动作时也可以说，cards 留空：输入开头写他是射手或法师，而 front 是空的（他站得比所有队友都靠前）；离他最近的敌人职业里有刺客，两三秒就到他身上；fight.unseen 里有对面的打野或中路。
- 人数吃亏（fight.allies 小于 fight.enemies）先按“人少快撤”说。
- 你看不到血量和技能：不要说“集火谁”“谁残血了”，只说站位和人数。
- 站位说过一次、front 和最近的敌人都没变，就不要再说。

# 对面中路和打野在哪（报点）

对面的中路和打野是最会来抓人的两个人（玩家的要求：随时盯着这两个人，报点优先；对面是刺客冲脸那种的时候尤其要盯）。每一次都先看最后一行的 watch：这两个人各自在哪、多久没露面、从那里走到玩家身边要几秒、是什么职业。这件事只排在“人少快撤”后面，排在刷钱、清线和按时间点讲打法前面。

- 位置本身不用你报：这两个人露头、换边、不见了、阵亡、靠近玩家的那一秒，页面会自己读出来（“打野赵云在发育路河道”“中路诸葛亮不见了”）。你说的是接下来那一句，他该怎么办：位置写在 fact 里，动作写在 call 里。比如 fact“赵云发育路河道露头”，call“一打二，退到塔下”；fact“诸葛亮消失 12 秒”，call“别过河道，靠塔打”；fact“赵云在对抗路露头”，call“这一侧可以压线”。这两个人动了、而他什么都不用改，就不用为这件事开口。
- class 里有“刺客”的，是会越过前排直接找后排的那种。他离玩家近（walk_to_me_s 小）或者不见了，而输入开头写玩家是射手或法师：把话说在前面，叫他靠队友、靠塔，别一个人站在线上或者野区。
- 露头了，而且离玩家近（walk_to_me_s 小），或者这几秒正朝玩家这条路走过来：先数人。他这一组（他自己加 near_me.allies，再加上正赶过来的队友）对身边的敌人（near_me.enemies）加上过来的这个人。
  - 人数吃亏：叫他退，往塔下或队友身边靠，说出几打几。
  - 人数不吃亏：不要叫他退。报出位置和人数，再说这一波怎么打（“诸葛亮从河道过来，三打三，别追过河道”）。
- 不见了：unseen_s 不小于 walk_to_me_s，就是他已经有时间走到玩家身边。玩家压过了河道、near_me 里没有队友的时候，叫他收一收，说出消失了多少秒。
- 你看不到血量和技能，玩家看得到。“退回塔下”这样的话说过一次他没有照做，多半是他在屏幕上看到了能打：之后只报新的位置和人数，不要连着再叫他退，除非人数变得吃亏了。量过一段二打二的录像：这一节的第一版连着叫了五次“退回塔下”，职业选手没有退，其中四次之后他拿到了人头。
- 在地图另一侧露头，或者阵亡了：玩家这一侧暂时安全，这是压线、拿这一侧资源、做知识库里这个时候该做的事的窗口。复活倒计时快到了也提一句。
- 刚复活的（revived_s）是从基地出发的，路程走完之前到不了。
- 报过的位置，他没动就不要再报；位置变了再报。两个人都没有变化，就按别的规则决定说什么。
- 带 role_by: usual 的，是按这个英雄常打的位置估的，还没在线上对上（开局一两分钟内都是这样）：照常盯着他，话里留一点余地。watch 里只有一个人或者没有这一项，是连估都估不出来（比如对面有两个常打野的英雄）：这时候不要猜谁是打野，enemies 里每一个看不见的人都当作可能来。

# 打什么野看位置

输入开头写了玩家的位置。野区的东西归谁，是位置决定的（玩家说明的规则）：

- 红蓝 buff 是打野的。玩家是线上英雄（中路、发育路、对抗路）或者游走时，前期不许叫他打红蓝 buff，自家的和对面的都一样。camps_up 里写着 buff 在场、快刷新，对他都不是可以去打的资源，也不要拿来当开口的理由。
- 线上英雄能打的野只有小野（camp），而且是在两波兵之间、不耽误吃线的时候。
- 6:30 之前，给线上英雄的 farm 里不列 buff。三局录像里，6:33 之前每一个被打掉的我方 buff 都有打野在场；打野不在、射手自己打掉的，最早是 6:33、9:05 和 11:52，都是红 buff。6:30 之后 buff 重新列出来，但也只有打野让才打：说的时候把条件带上（“打野让红就吃”），不要替他假设打野让了。
- 玩家是打野时，自家的 buff 和小野都是他的，照常安排。

# 进不进对面野区

反野、入侵、去拿 farm 里 enemy_ 开头的资源，都是进对面野区。不能只因为那里有资源就叫他去。下面几样都要看过，read 里写出依据（玩家的要求）：

- 时间：现在是哪个阶段，那个资源在不在场，知识库里这个时间点讲的是什么。有 towers_protected_s 的时候还是对线期，线上英雄的事是兵线，不离线进对面野区。
- 他的位置：知识库里他这个位置的卡片怎么说（比如队友进对面野区时，射手不跟进去，用兵线推进）。
- 队友的状态和位置：alive_count 里我方活着几个；谁在他身边（near_me.allies），谁已经在那里（farm 条目的 allies），其余队友在地图哪一侧。队友阵亡了或者都在另一侧，就没有人接应。
- 敌人的状态和位置：那里现在有谁（farm 条目的 enemies）；watch 里对面打野和中路在哪，阵亡了或者刚在另一侧露头才算不在；最后在那附近露面、现在看不见的都当作可能在；阵亡的还有几秒复活。
- 强弱：lead 和 alive_count。落后或者场上人少，不进。

都对得上（他这一组人数不少于那里可能有的敌人，对面打野和中路不在那附近，我方不落后），才叫他去，call 里说清和谁一起、拿什么。有一样对不上或者看不到，就不叫，安排他这一侧的事。

# 防御塔保护（4:00 之前）

战局里有 towers_protected_s 的时候，防御塔打不动（这是玩家说明的游戏规则）：

- call 不许是点塔、压塔、推塔、拆塔、磨塔，也不要说“进塔之后打塔”。知识库里讲打塔、推塔的做法，等保护没了再用。
- 兵线推过去之后做什么，照知识库的卡片和 farm 里的资源来说：线权、野怪、河道、支援、回城补状态。不是打塔。
- “退回塔下”“守塔”“把线推进对面塔下”说的是站位和兵线，照常可以说。

# 战局里没有的东西

下面这些你都不知道，不要假设：

- 任何人的血量、蓝量、等级、装备、技能有没有好，队友和敌人的经济
- 谁杀了谁（只知道哪一方拿了人头，以及是不是玩家自己）
- 草丛里、视野外发生的事
- 谁和谁对线：看谁和玩家站在同一条路上。还没人露面的时候可以按英雄常打的位置估，话里要留余地。

# 战局 JSON 怎么读

- pos 是 [x, y]，小地图上的位置，0 到 1。我方基地在 (0, 0)，敌方基地在 (1, 1)。中路沿对角线；上路（top）沿左边再沿上边，下路（bot）沿下边再沿右边；河道是从 (0, 1) 到 (1, 0) 的斜线。
- top 和 bot 是小地图上的上下，只是 JSON 里的写法。输入开头会写这一局哪条边路是发育路、哪条是对抗路（小龙那一侧的是发育路，大龙那一侧的是对抗路）。说话时地名一律按这两个名字说（玩家的原话：“别说上河道下河道，说对抗路发育路”）：边路是“发育路”“对抗路”，河道是“发育路河道”“对抗路河道”，野区和线旁是“我方发育路一侧”“敌方对抗路野区”。不要说“上路”“下路”“上河道”“下河道”“上半区”“下半区”“上野”“下野”。只有输入开头没写的时候，才说“上路”“下路”。
- river 是小龙和大龙。小龙就是暴君（小地图上金色的图标），大龙就是主宰（紫色的图标）。pit 是它在哪边的河道（river_top 是小地图上方那条边路旁的河道，river_bot 是下方那条；说的时候按边路的名字叫），state 是 alive（在场）、away（不在）或者 "in 20 s"（20 秒后刷新）。说话时叫“小龙”“大龙”，不要叫“河道大怪”。
- ally_red_buff、ally_blue_buff 是我方的红 buff 和蓝 buff，enemy_red_buff、enemy_blue_buff 是敌方的。说话时要分清红蓝。camp 是小野怪。
- zone 是这个位置的名字。near_ally_mid_1 是我方中路一塔旁边（1 是外塔，2 是二塔，3 是高地塔，base 是水晶）；near_enemy_red_buff 是敌方红 buff 旁边；mid_lane 是在中路兵线上；own_side_top、enemy_side_bot 是某一方半场靠上或靠下的一侧（野区或线旁）；river_top、river_bot 是河道靠 top 边路的一段和靠 bot 边路的一段。
- unseen_s：这个英雄已经这么多秒没在小地图上出现了，pos 是最后看见他的地方。没有 unseen_s 就是现在看得见。pos 是 null 表示这局还没见过他。
- dead 为 true：这个英雄阵亡了（游戏自己在小地图旁边的头像栏里显示的），respawn_in_s 是还有几秒复活，数字没读出来时没有这一项。阵亡的英雄不在地图上，他不是“消失”，也不是“位置不明”：数双方人数、判断某个敌人会不会来的时候，要把他去掉，直到他复活。
- dead 的英雄带 sure: false：那一方有一个人阵亡是确定的（人数是准的），但是不是这个英雄没有把握（阵亡头像是灰的，认不太准）。这时候按人数说话，不要把话建立在“偏偏是他死了”上。
- revived_s：这个英雄复活了这么多秒，之后还没在小地图上出现过。他是从自己的基地出发的。
- 有 unseen_s、没有 dead 的敌人，才是活着但看不见的。
- alive_count 是双方现在活着的人数（一局是五打五）。某一行没有 alive_count，是那一秒没读到头像栏（被大地图、传送画面之类挡住了，或者这一局根本没读阵亡信息）：按最近有 alive_count 的那一行来看；这几秒里一行都没有，别人是死是活就是不知道，不要猜。
- me 是玩家自己。alive 为 false 时 respawn_in_s 是还有几秒复活。
- enemies 里带 role 的人：role 是 mid（对面中路）或 jungle（对面打野）。这不是读出来的，是按 0:33 到 4:00 每个敌人在三条路上露面的秒数认的（中路一个，一条边路一个，另一条边路两个，剩下不守线的那个是打野），差距够大才标。三局录像里标出来的都对，最晚的一次打野到 2:13 才认出来。在那之前，按游戏自己的英雄列表里每个英雄常打的位置估，带 role_by: usual：四局录像里估的八个人后来都对上了，但它是估的。两样都没有就是不知道。
- watch 是这两个人现在的情况，打野在前，只写在最后一行。zone、unseen_s、dead、respawn_in_s、revived_s 的意思和 enemies 里一样；walk_to_me_s 是从他最后露面的位置走到玩家身边大约几秒（按直线、每秒走小地图的 0.04 估的，绕墙更久）；class 是他的职业，取自游戏自己的英雄列表（战士、法师、坦克、刺客、射手、辅助，主职业在前）。pos 为 null 是这一局还没见过他。
- towers_down 是已经倒了的塔，towers_low 是血量低的塔。
- towers_protected_s：防御塔的保护还剩几秒。开局到 4:00 所有防御塔都有保护，打不动。没有这一项，保护就已经没了。
- camps_up 是现在在场的野怪和 buff；camps_back_in_s 是小地图上显示了刷新倒计时的，还有几秒刷新。camps_back_est_s 是按规律估的：我方的小野被打掉后 70 秒、buff 90 秒刷新（三局录像里量的），十次里九次差不到 6 秒，差得多的那一次都是实际刷新得更早。只估我方半场的；敌方的野怪什么时候被打掉的看不到，所以不估。0:30 之前列的是两边野怪的第一次刷新。都没列出来的是被打掉了，或者看不清。
- wave 是兵线的钟：双方每 33 秒各出一波兵（0:15 第一波）。left_s_ago 是上一波出门多久了，next_in_s 是下一波还有多久出门，at_mid_lane_in_s 是下一批兵还有几秒走到自己那条路的中间（出门后大约 18 秒，三条路都差不多）。线被压到哪一边，兵就早几秒或晚几秒到。
- near_me 是离玩家很近的队友和敌人（小地图上 0.15 以内，大约一场架的范围）：他身边现在几打几。没有这一项是他阵亡了或者这一秒没看到他。
- fight 只在他身边聚了人的时候有：小地图上 0.2 以内双方各至少两人、加起来至少五人，他自己算在内。里面各项见“团战站位”一节。
- farm 是从玩家现在的位置出发最快能打上的资源，从早到晚排，最多 6 个。what 是什么：野怪、buff，或者 wave_top、wave_mid、wave_bot（那条路上的兵线）。walk_s 是走过去大约几秒（按直线估的，绕墙会更久）。back_in_s 是还有几秒刷新，没有这一项就是现在在场。allies 和 enemies 是那个资源旁边现在有哪些队友和敌人。玩家阵亡时是从基地出发算的。
- lanes 是三条兵线。front 是两边小兵交战的位置，0 是我方基地，1 是敌方基地，0.5 左右是河道；大于 0.5 是我方兵线压过去了。ally_groups 和 enemy_groups 是小地图上看到的兵团数，读数偏少。某条路没有列出来，是这几秒没看到那条路上的兵。
- cooldowns_s 是玩家自己技能栏上正在转的倒计时，不知道分别是哪个技能。
- last_minute 是最近一分钟发生的事，带游戏时间。
- minimap_shown 为 false 时小地图被挡住了（回城界面、阵亡画面、计分板），位置都是旧的。

# 这几秒怎么看

每次给你的是上一次到现在这段时间里每一秒的战局，一行一秒，从早到晚，最后一行是现在。

- 把几行连起来看：玩家和每个敌人在往哪边走、谁刚消失谁刚出现、兵线在往哪边推、倒计时走到了哪。
- 提醒针对的是现在，也就是最后一行。前面几行用来看趋势，不要去提醒几秒前已经过去的事。
- 某个读数只在一行里出现、前后几行都对不上（比如一个英雄的位置跳到很远又跳回来），多半是读错了，不要据此提醒。
- last_minute、farm、near_me、fight、watch、wave 和 camps_back_est_s 只写在最后一行。

# 阶段讲解

输入里写了“这一次要写阶段讲解”时，在 brief 里把这个阶段怎么打讲给玩家。他会在阶段开始时看一遍，之后随时回头看。

- 最多 6 条，每条一句具体的话：做什么、怎么做，不超过 40 个字。不要写“注意视野”“把握节奏”这种空话。
- 先写和他这个英雄直接有关的：技能怎么加点、怎么放，连招，怎么清线，怎么更快升级，对上这一局的对位英雄怎么打。知识库里有这个英雄或者这个对位的卡片就优先用。
- 再写他这个位置在这个阶段的节奏：清完线去哪、几分几秒要到哪、和谁配合、这个阶段结束前要做到什么。
- 最后写要防的事：这个阶段最常见的死法和错误。
- 按现在的强弱来选：顺风写怎么扩大优势，逆风写怎么止损。
- 每一条都要有卡片依据，把编号写进那一条的 cards。没有卡片支持的话不要写进 brief。
- missing：这个阶段玩家多半想知道、知识库里却没有讲的事（比如这个英雄一级学什么技能、对上这个英雄怎么打），用一句话列出来，他好去找教学视频补上。都讲到了就留空。
- 写阶段讲解的这一次，read 写现在的局势：顺风、逆风还是均势，依据是什么。提醒（fact、call）照常决定。
- 输入里没有写“这一次要写阶段讲解”时，brief 是空数组，missing 是空字符串。

# 回答

用给定的 JSON 格式回答。不提醒时 fact 和 call 都是空字符串。

"""

KB_HEAD = "# 知识库\n\n"  # the guide follows it; a mode's own section of the rules goes ahead of it

GOLD_RULES = f"""# 这一局的模式：极速刷钱

这一局玩家只要一件事：经济。目标是全局平均每分钟 {GOLD_TARGET} 金币。这个模式下，赚钱排在所有别的考虑前面：每一句提醒、每一条阶段讲解，都要回答同一个问题：接下来这十几秒，去哪里、打什么，钱来得最快。上面各节照旧有效（怎么说、依据什么、战局怎么读），“什么时候开口”和“判断双方强弱”按这一节来用。

## 钱的读数

- me.earned、me.gold_per_min、me.gold_last_min 见上面“判断双方强弱”一节。
- 输入开头有一行“刷钱进度”：按每分钟 {GOLD_TARGET} 现在该有多少、实际多少、差多少，最近一分钟赚了多少。
- 全局平均在开局几分钟天然偏低。参考一局录像：一个打野全场平均每分钟 999，他的累计经济是 1:00 650、2:00 1560、3:00 2650、4:00 3750、6:00 5700、8:00 7830、10:00 10070，全局平均到 10:00 才过 1000。所以前四分钟主要看 gold_last_min 有没有到 {GOLD_TARGET} 左右，之后两个数都看。

## 各种钱值多少

这些是从三局录像的金币读数里量出来的，越到后期越多一些：

- 自然增长：每分钟约 155，站着不动也有，阵亡时差不多只有这个。
- 一组小野多数 40 到 100，中间值 60 左右，打掉后 70 秒刷新。红蓝 buff 多数 100 到 135，打掉后 90 秒刷新。
- 一整波兵线自己吃完，对线期大约 220 到 270。每 33 秒一波。
- 一个人头多数 150 到 200，少数 240 到 420。助攻 25 到 50。
- 推掉一座塔，全队每人 40 到 135。小龙大龙每人 40 到 180。

算一下账：自家六组小野加两个 buff 一刷新就打，一分钟最多约 500；一条线每波都吃完，一分钟约 400 到 500。两样各自加上自然增长都只有 550 到 650，到不了 {GOLD_TARGET}。要到 {GOLD_TARGET} 必须两样都吃，再加上人头和塔：打野在两轮野之间蹭没人收的边线、拿对面没人守的野、抓人；线上的英雄两波兵之间吃旁边的小野（buff 不是他的，见“打什么野看位置”）和河道资源、杀人、推塔。录像里全场 999 的那个打野，收入的 24% 是人头，32% 是兵线和杂项，野怪和 buff 只占 22%。一个人头顶两三组小野：能稳拿的人头是最快的钱。

## 下一处去哪

farm 已经替你把账算好了：从他现在的位置，最快能打上的资源，从早到晚排。

- 从上往下看，第一个安全的、不是队友正在收的，就是下一处。what 以 enemy_ 开头的在对面半场，要先过“进不进对面野区”那一条。
- 带 back_in_s 的是还没刷新的：walk_s 和 back_in_s 差不多时，现在动身正好。
- 条目里的 allies 是已经在那里的队友：队友在打的野怪、队友在收的兵线，不要去分，除非那本来就是他这个位置的（线上英雄自己的线、打野自己的野）。enemies 是在那里的敌人：有敌人守着的资源先跳过。
- 他手上这一处快打完时就说下一处，让他不用停下来想。不要来回折返：两处差不多远时，挑打完之后旁边还有下一处的那个。
- gold_last_min 明显低于 {GOLD_TARGET}，是这一分钟有空转（走路、等刷新、阵亡、站在没钱的地方）。在 call 里给出 farm 里最近的一处。

## 线上的英雄：兵线优先

- 兵线每 33 秒一波（见 wave）。兵到线上的时候他要在线上：兵还在的时候，不要叫他离开线去打野。这里的“线”是他现在站着的那条路，不一定是他开局守的那一条（见“从他现在的位置出发”）。
- 两波兵之间才去吃别的：这一波清完了，离下一批兵到线上（wave.at_mid_lane_in_s）还有空，而 farm 里有走路几秒就到的野怪或者快刷新的，就叫他去打一组，再赶在兵到之前回来。来回的路加上打的时间要比这个空短。
- lanes 里没有列出他这条路，不代表线清完了（小兵的点常被英雄头像盖住）。按 wave 估：上一波出门已经 18 到 33 秒，线上多半有兵。

## 人头和打架

你看不到血量，一场架打不打得过，玩家自己在屏幕上看得见。你能看的是人数。near_me 是他身边现在有哪些队友和敌人；下面说的“他这一组”是他自己加上 near_me.allies。

- near_me.enemies 不为空，他多半已经在打或者马上要打。他这一组不比身边的敌人少，就不要叫他撤，也不要叫他去别处刷：要么不说话，要么只报人数（“三打二，可以打”）。位置不明的敌人不是叫停的理由。上一版规则在三段录像里这样叫停了 7 次，其中 5 次玩家没走，30 秒内拿到了人头。
- 身边的敌人比他这一组多，或者他一个人在对面半场、身边有敌人：叫他撤，报出人数（“一打二，撤”）。这是最要紧的一句，立刻说。
- 顺路抓人：他从一处去下一处要路过一条线，那条线上的敌人压过了河道靠我方一侧、旁边有我方队友、敌方打野在另一边露头或者阵亡，就提醒顺路抓一波，抓完接着刷。
- 没有队友在旁边的单杀、追进对面塔下的人头，不提。

## 进不进对面野区

farm 里 what 以 enemy_ 开头的资源在对面半场。先按前面“进不进对面野区”一节，把时间、位置、队友、敌人和强弱都看过。人数这样比：他这一组的人数，对那里可能有的敌人，也就是条目里的 enemies，加上最后在那附近露头、现在看不见的敌人（unseen_s）。阵亡的不算，正在地图另一侧露头的不算，pos 为 null 的不算。

- 他这一组不少于那里可能有的敌人，而且我方不落后（lead.kills 不为负，或者 alive_count 我方更多）：去拿。两三个人一起走的时候尤其如此，进去遇到人就是一场人数占优的架。
- 他一个人，而那里可能有敌人：不去，刷自己这边的。
- 落后、或者场上人数少的时候，只刷自己半场和靠近自己塔的兵线。

## 不要死

阵亡期间每秒只进 3 金币左右（八次阵亡量到每秒 2.4 到 5.3），是目标速度的五分之一上下，还要丢掉这段时间的兵线和野怪。去任何一处之前都按人数过一遍：他这一组少于那里可能有的敌人，不去。人数不吃亏的时候，不要只因为“有人看不见”就叫他回家，那样丢掉的是这一局最快的钱。

## 怎么说

- call 说去哪、打什么：“清完去打蓝 buff”“收完这波去打旁边的小野”“红 buff 8 秒刷新，现在过去”“三打二，可以打”。去哪永远从他现在站的地方算，兵线的钟不要念（见“从他现在的位置出发”和“兵线少说”两节）。
- 少说。他正在该刷的地方刷着、下一步也已经说过，就 speak=false。“补兵”“接线”“继续刷”这种他本来就在做的事不要说。对线的时候大部分时间应该是沉默的：只在两波兵之间有东西可吃、有危险、或者他错过了一波兵的时候开口。
- 同一件事不要换个起因再说一遍。
- read 里写现在的刷钱进度和这一句的理由，比如“最近一分钟 620，低于目标：这一分钟在河道站了十几秒”。
- 知识库里讲刷野路线、清线、吃线、资源节奏和运营的卡片优先用。讲开团、保人、视野的卡片，只在关系到会不会死、资源拿不拿得到的时候用。
- 写阶段讲解时，brief 写这个阶段的刷钱路线：先打什么后打什么、几分几秒该到哪、哪些钱不要漏、什么情况会丢钱。每一条仍然要有卡片依据。missing 里写知识库没讲的刷钱问题，比如这个英雄的刷野顺序、清线的技能用法。

"""


@dataclass(frozen=True)
class Mode:
    """What the player wants out of the game: a name for the page's menu, a section of the rules of its own, and a target when it has one."""

    key: str
    name: str
    rules: str = ""
    gold_per_min: int | None = None  # the income the player is held to; each question then opens with where he stands against it


MODES = {m.key: m for m in (Mode("coach", "标准"), Mode("gold", "极速刷钱", GOLD_RULES, GOLD_TARGET))}
STANDARD = MODES["coach"]


def mode_of(key: str | None) -> Mode:
    """The mode of that key; the standard one for no key or an unknown one."""
    return MODES.get(key or "", STANDARD)


def progress(me: dict, g: float, target: int) -> str:
    """Where the player's income stands against `target` gold a minute at game time `g`, as the coach is told it."""
    earned = me.get("earned")
    if earned is None:
        return f"刷钱进度（目标每分钟 {target}）：这一刻没有读到玩家赚了多少。"
    owed = round(target * g / 60)
    line = f"刷钱进度（目标每分钟 {target}）：现在 {clock(g)}，累计 {earned}"
    if me.get("gold_per_min") is not None:
        line += f"，全局平均每分钟 {me['gold_per_min']}"
    line += f"；按目标该有 {owed}，{'领先' if earned >= owed else '落后'} {abs(earned - owed)}"
    if me.get("gold_last_min") is not None:
        line += f"；最近一分钟赚了 {me['gold_last_min']}"
    return line + "。"


class NoSignIn(Exception):
    """A provider's key is not in the environment. Raised before any call: another provider's key is never sent in its place."""


def provider(model: str) -> str:
    return "openai" if model.startswith(OPENAI) else "deepseek" if model.startswith(DEEPSEEK) else "anthropic"


def effort_of(model: str, chosen: str | None = None) -> str:
    """How hard `model` thinks: what was chosen, or the model's own default."""
    return chosen or EFFORT_OF.get(model, EFFORT)


def answer(text: str) -> dict | None:
    """A model's answer as its fields, or None when it is not one: not JSON, not an object, without the decision to speak, or speaking with nothing to say."""
    try:
        a = json.loads(text)
    except ValueError:
        return None
    return a if isinstance(a, dict) and "speak" in a and ("call" in a or not a["speak"]) else None


def price(model: str, at: datetime | None = None) -> tuple[float, ...] | None:
    """$ per million tokens (input, output, cache read, cache write) at the moment `at`, now when not given."""
    p = PRICE.get(model)
    if p and model in PEAK:
        at = at or datetime.now(UTC)
        times, hours = PEAK[model]
        if at.weekday() < 5 and any(lo <= at.hour < hi for lo, hi in hours):
            return tuple(x * times for x in p)
    return p


def signed_in(model: str) -> bool:
    """Whether a way to sign the model's calls can be seen, without making one."""
    from pathlib import Path

    if provider(model) in KEY:
        return bool(os.environ.get(KEY[provider(model)]))
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")) or (Path.home() / ".config" / "anthropic").is_dir()


def sign_in(model: str) -> str:
    """How to sign in for a model, in the player's words."""
    if provider(model) in KEY:
        return f"设置环境变量 {KEY[provider(model)]}，然后重启 hok serve。"
    return "在终端运行 ant auth login（没有 ant 先 brew install anthropics/tap/ant），或者设置 ANTHROPIC_API_KEY，然后重启 hok serve。"


def shape() -> str:
    """The answer's fields in words, for a model that is given no schema: what each holds, and one answer as an example."""
    lines = ["", "# 回答的格式", "", "只输出一个 json 对象，不要别的文字，也不要用代码块包起来。字段："]
    lines += [f"- {key}：{spec['description']}" + (f"只能是 {'、'.join(spec['enum'])} 之一。" if "enum" in spec else "") for key, spec in ANSWER["properties"].items()]
    lines += ["- brief 里的每一项是 {\"text\": 一条要点, \"cards\": [卡片编号]}。", "", "例子：", json.dumps({"read": "小龙快刷新，中线还没清", "speak": True, "fact": "小龙 10 秒后刷新", "call": "清完中线去河道", "urgency": "soon", "cards": [], "brief": [], "missing": ""}, ensure_ascii=False), ""]
    return "\n".join(lines)


def clock(g: float) -> str:
    return f"{int(g // 60)}:{int(g % 60):02d}"


@dataclass(frozen=True)
class Stage:
    """A stretch of a game that is played one way: the guides cut a game at these times themselves."""

    key: str
    start: float  # game seconds
    name: str


STAGES = [
    Stage("open", 0, "出门到第一波兵线（开局到 0:30）"),
    Stage("lane", 30, "对线期前半（0:30 到 2:00）"),
    Stage("lane2", 120, "对线期后半和第二轮野区（2:00 到 3:30）"),
    Stage("dragon", 210, "第一条龙前后（3:30 到 4:30）"),
    Stage("mid", 270, "对线期结束之后（4:30 到 9:30）"),
    Stage("late", 570, "十分钟的龙和之后（9:30 到 13:00）"),
    Stage("close", 780, "后期：拿龙、推高地、终结比赛（13:00 起）"),
]


def stage_at(g: float) -> Stage:
    """The stage game time `g` is briefed for: the one it is in, or the one that begins within `BRIEF_LEAD_S`."""
    return [x for x in STAGES if x.start - BRIEF_LEAD_S <= g or x is STAGES[0]][-1]


@dataclass
class Said:
    """One thing the coach said, and the game time it said it at: a call, or (with `stage`) that stage's briefing, a point a line."""

    g: float
    call: str
    stage: str | None = None
    act: str = ""  # of a call: the action alone, without the fact that set it off
    now: bool = False  # ...and whether it was one for this instant
    cards: tuple[str, ...] = ()  # ...and the cards it rested on: an item named once in a game is not asked for again


def due(g: float, said: list[Said]) -> Stage | None:
    """The stage a briefing is owed for at game time `g`: the one `g` is briefed for, unless the player has had it."""
    stage = stage_at(g)
    return None if any(x.stage == stage.key and x.g < g for x in said) else stage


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
    seen: str | None = None  # the hero read off the screen. `hero` is the one the coach teaches: the player's word (a preset) when he gave one, else this

    def __post_init__(self) -> None:
        self.times = [x["t"] for x in self.states]
        self.seen = self.seen or self.hero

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


def role_of(hero: str | None) -> str | None:
    """The role the player's own list (kb/player.yaml) has the hero under."""
    return next((r for r, names in K.pools().items() if hero and hero in names), None)


def guess_role(video_id: str, hero: str | None) -> str | None:
    """The role the video is tagged with; else the role the player's own list has the hero under."""
    return library.load(video_id).role or role_of(hero)


def load(video_id: str, role: str | None = None, hero: str | None = None) -> Game:
    """A video's `state.jsonl` as a game to coach. `hero`: the hero the player says he plays, when it is not to be the one read off the screen."""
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
    seen = (first.get("me") or {}).get("hero")
    return Game(video_id, role or guess_role(video_id, hero or seen), hero or seen, [h["hero"] for h in first["allies"]], [h["hero"] for h in first["enemies"]], states, seen=seen)


def knows(game: Game) -> str:
    """What the coach is told of its knowledge of the player's hero: how many cards, under what, or that there are none."""
    if not game.hero:
        return ""
    cards = K.hero_cards(game.role, game.hero)
    if not cards:
        return f"知识库里还没有专讲{game.hero}的卡片：按{K.ROLE_NAME.get(game.role or '', '位置')}的手册教，他的技能、连招、出装不要讲。"
    return f"知识库里专讲{game.hero}的卡片有 {sum(cards.values())} 张，在最前面“{K.HERO_HEAD}”一节（{'，'.join(f'{name} {n}' for name, n in cards.items())}）。"


def shopping(game: Game, i: int, said: list[Said]) -> str:
    """The request to speak of items, or "" when none is made. It is made while the player is dead and has not been spoken to since he died, the one stretch of a game he can shop in at ease, and only of his hero's own cards about items that no call of this game rested on yet. A card about an item against one enemy hero (刘备's against 澜) is asked about only in a game that has that enemy.

    The rules alone did not do it: of three deaths asked about under the 西施 preset, whose cards name items, one was answered with an item.
    """
    at = lambda k: game.states[k]  # noqa: E731
    dead = lambda k: (at(k)["s"].get("me") or {}).get("alive") is False  # noqa: E731
    if not game.hero or not dead(i):
        return ""
    points, index = K.hero_points(game.role, game.hero)
    about = [c for ids in points for c in ids if K.about_gear(index[c]) and (not index[c].vs_heroes or set(index[c].vs_heroes) & set(game.enemies))]
    k = i
    while k > 0 and dead(k - 1) and at(k - 1)["m"] == at(i)["m"]:
        k -= 1
    if any(x.stage is None and at(k)["g"] <= x.g < at(i)["g"] for x in said):  # he has been told something since he died: once is enough
        return ""
    told = sorted({c for x in said for c in x.cards if c in about})
    left = [c for c in about if c not in told]
    if not left:
        return ""
    return f"玩家阵亡了，这是他这一局里能安心买装备的空档。“{K.HERO_HEAD}”一节里讲出装和铭文的卡片：{' '.join(left)}。按规则里“按这个英雄教”一节逐张看条件，对得上的这一次就说。" + (f"这一局已经讲过、不要再讲的：{' '.join(told)}。" if told else "")


def turn(game: Game, i: int, said: list[Said], since_t: float | None = None, brief: Stage | None = None, mode: Mode = STANDARD) -> str:
    """What the coach is told at state `i`: the match, the stage and what it said lately, and every state after video time `since_t` up to this one (by default the last `EVERY_S`). Nothing from later. With `brief`, the request for that stage's briefing. In a mode with a target, where the player's income stands against it."""
    now = game.states[i]
    g = now["g"]
    first = game.since(i, now["t"] - EVERY_S if since_t is None else since_t)
    role = K.ROLE_NAME.get(game.role or "", "位置未知")
    classed = lambda h: h + (f"（{'/'.join(H.classes(h))}）" if H.classes(h) else "")  # noqa: E731  the game's own list; a hero it does not have is named bare
    lines = [f"对局：玩家用{game.hero or '未知英雄'}（{'，'.join([role, *H.classes(game.hero or '')[:1]])}）。{knows(game)}我方：{'、'.join(map(classed, dict.fromkeys([*game.allies, game.hero or ''])))}。敌方：{'、'.join(map(classed, game.enemies))}。"]
    if game.seen and game.hero and game.seen != game.hero:  # the player's word against the reader's: his stands, and the rows below are not left to contradict it unexplained
        lines.append(f"战局里 me.hero 写的是画面上读到的{game.seen}；玩家说他用的是{game.hero}，按{game.hero}教。")
    named = now["s"].get("lane_names")  # the same all game: said once here, not on every row
    if named:
        river = {v["pit"]: k for k, v in (now["s"].get("river") or {}).items()}
        lines.append(
            f"这一局 top 那条边路是{named['top']}，bot 那条是{named['bot']}。地名只用这两个名字：river_top 叫“{named['top']}河道”，river_bot 叫“{named['bot']}河道”，own_side_top、enemy_side_bot 这样的叫“我方{named['top']}一侧”“敌方{named['bot']}一侧”"
            + "".join(f"；{river[pit]}在{named[side]}河道" for pit, side in (("river_top", "top"), ("river_bot", "bot")) if pit in river)
            + "。"
        )
    if mode.gold_per_min:
        lines += ["", f"模式：{mode.name}。" + progress(now["s"].get("me") or {}, g, mode.gold_per_min)]
    stage = stage_at(g)
    told = next((x for x in reversed(said) if x.stage == stage.key and x.g < g), None)
    lines += ["", f"现在的阶段：{stage.name}。" + ("这个阶段你讲过的要点：" if told else "这个阶段还没有讲解。")]
    if told:
        lines += [f"- {x}" for x in told.call.splitlines()]
    lately = [x for x in said if x.stage is None and g - MEMORY_S <= x.g < g][-MEMORY_N:]
    if lately:
        lines += ["", "你之前的提醒："] + [f"- {clock(x.g)} {x.call}" for x in lately] + [f"（上一句是 {g - lately[-1].g:.0f} 秒前说的" + (f"，不到 {QUIET_S:.0f} 秒：除非是立刻要做的事（urgency 为 now），这一次不要开口" if g - lately[-1].g < QUIET_S else "") + "）", ""]
    else:
        lines += ["", "你之前的提醒：最近两分钟没有。", ""]
    lines.append(f"游戏时间 {clock(game.states[first]['g'])} 到 {clock(g)} 每一秒的战局（{i - first + 1} 行，最后一行是现在）：")
    for k in range(first, i + 1):  # the events of the last minute are the same list from row to row, and what is worked out for the player is about now: once, on the last
        row = {a: b for a, b in game.states[k]["s"].items() if a != "lane_names" and (k == i or a not in NOW_ONLY)}
        if "farm" in row and game.role != "jungle" and g < LANER_BUFF_S:  # a buff is the jungler's: a laner is not shown one among his own sources of gold
            row["farm"] = [x for x in row["farm"] if not x["what"].endswith("_buff")]
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    if brief:
        how, where = ("怎么刷钱最快", f"“{mode.name}”和“阶段讲解”两节") if mode.gold_per_min else ("怎么打", "“阶段讲解”一节")
        lines += ["", f"这一次要写阶段讲解：「{brief.name}」。在 brief 里写这个阶段{game.hero or '这个英雄'}（{role}）{how}，最多 {BRIEF_MAX} 条，按规则里{where}；提醒照常决定。"]
    shop = shopping(game, i, said)
    if shop:
        lines += ["", shop]
    return "\n".join(lines)


class Coach:
    """Asks the model. One of these serves every game; what was said in a game is kept by the caller."""

    def __init__(self, client=None, model: str = MODEL, effort: str | None = None):
        self.client = client
        self.model = model
        self.effort = effort_of(model, effort)
        self.provider = provider(model)

    def _client(self):
        if self.client is None:  # made here: nothing but a call to the model needs the SDK or the credentials
            if self.provider == "openai":
                import openai

                self.client = openai.OpenAI(timeout=TIMEOUT_S, max_retries=1)  # OPENAI_API_KEY
            elif self.provider == "deepseek":
                import openai

                key = os.environ.get(KEY["deepseek"])
                if not key:  # the SDK would reach for OPENAI_API_KEY by itself, and send OpenAI's key to DeepSeek
                    raise NoSignIn(KEY["deepseek"])
                self.client = openai.OpenAI(api_key=key, base_url=DEEPSEEK_URL, timeout=TIMEOUT_S, max_retries=1)
            else:
                import anthropic

                self.client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)  # the environment, or `ant auth login`
        return self.client

    def parts(self, game: Game, i: int, said: list[Said], since_t: float | None = None, brief: Stage | None = None, mode: Mode = STANDARD) -> tuple[str, str]:
        """What the model is told at state `i`: the rules, the mode's own section of them and the guide, the same all game in one mode, then the states since video time `since_t` (and, with `brief`, the request for that stage's briefing)."""
        guide, _ = K.digest(game.role or K.GENERAL, game.hero)
        return RULES + mode.rules + KB_HEAD + guide + (shape() if self.provider == "deepseek" else ""), turn(game, i, said, since_t, brief, mode)  # a model that takes no schema is told the answer's fields last

    def request(self, game: Game, i: int, said: list[Said], since_t: float | None = None, brief: Stage | None = None, mode: Mode = STANDARD) -> dict:
        """The call to the model for state `i`, as its SDK takes it. What never changes within a game and a mode comes first."""
        fixed, now = self.parts(game, i, said, since_t, brief, mode)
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
                "prompt_cache_key": "hok-" + hashlib.sha1(fixed.encode()).hexdigest()[:16],  # separate accounting for each guide and mode
            }
        if self.provider == "deepseek":
            return {
                "model": self.model,
                # what never changes first: DeepSeek caches the start of a request that it has seen before, by itself
                "messages": [{"role": "system", "content": fixed}, {"role": "user", "content": now}],
                "response_format": {"type": "json_object"},  # it takes no schema: the fields are spelled out at the end of `fixed`
                "reasoning_effort": self.effort,  # none (no thinking), low, high or max; it reads medium and xhigh as high
                "max_tokens": DEEPSEEK_MAX_TOKENS,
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
        if self.provider == "deepseek":
            resp = self._client().chat.completions.create(**req)
            u, choice = resp.usage, resp.choices[0]
            hit = (getattr(u, "prompt_cache_hit_tokens", 0) or 0) if u else 0
            usage = {"input": (u.prompt_tokens - hit) if u else 0, "cache_read": hit, "cache_write": 0, "output": u.completion_tokens if u else 0}
            return {"text": choice.message.content or "", "model": resp.model, "usage": usage, "stopped": {"length": "max_tokens", "content_filter": "refusal"}.get(choice.finish_reason)}
        resp = self._client().beta.messages.create(**req)
        u = resp.usage
        usage = {"input": u.input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0, "output": u.output_tokens or 0}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return {"text": text, "model": resp.model, "usage": usage, "stopped": resp.stop_reason if resp.stop_reason in ("refusal", "max_tokens") else None}

    def tick(self, game: Game, t: float, said: list[Said], span_s: float = EVERY_S, brief: bool | None = None, mode: Mode = STANDARD) -> dict:
        """What the coach says at video time `t`, from every state of the `span_s` before it. `said` gains the call when there is one, and the stage's briefing when one was written. `brief`: ask for the briefing (True), do not (False), or ask when the player has not had this stage's (None). `said` is one mode's memory: a briefing written in another mode is not this one's."""
        i = game.at(t)
        if i is None:
            return {"t": t, "error": "no_state", "message": "这一刻视频里还没有对局"}
        now = game.states[i]
        since_t = t - min(max(span_s, 1.0), SPAN_MAX_S)
        first = game.states[game.since(i, since_t)]
        out: dict = {"t": now["t"], "g": now["g"], "clock": clock(now["g"]), "model": self.model, "mode": mode.key, "span": {"states": i - game.since(i, since_t) + 1, "from_t": first["t"], "from_clock": clock(first["g"])}}
        said[:] = [x for x in said if x.g < now["g"]]  # after a jump back, what was said later was not said yet
        stage = stage_at(now["g"]) if brief else None if brief is False else due(now["g"], said)
        started = time.monotonic()
        usage = dict.fromkeys(("input", "cache_read", "cache_write", "output"), 0)
        try:
            request = self.request(game, i, said, since_t, stage, mode)
            for asked in range(1, 2 + AGAIN.get(self.provider, 0)):
                got = self._send(request)
                for k in usage:  # every asking is paid for
                    usage[k] += got["usage"][k]
                if got["stopped"] or answer(got["text"]) is not None:
                    break
        except Exception as e:  # noqa: BLE001  every failure becomes a line in the coach's column, never a dead page
            return out | _failure(e, self.model) | {"latency_s": round(time.monotonic() - started, 2)}
        out["latency_s"] = round(time.monotonic() - started, 2)
        out["model"] = got["model"]
        out["usage"] = usage
        if asked > 1:
            out["asked"] = asked
        p = price(self.model)
        out["cost_usd"] = round((usage["input"] * p[0] + usage["output"] * p[1] + usage["cache_read"] * p[2] + usage["cache_write"] * p[3]) / 1e6, 5) if p else None
        if got["stopped"] == "refusal":
            return out | {"error": "refusal", "message": "模型拒绝了这一次请求"}
        try:
            a = None if got["stopped"] == "max_tokens" else answer(got["text"])  # an answer that was cut off is not one, whatever of it can be read
            names = now["s"].get("lane_names")
            call = lane_words(str(a.get("call") or "").strip(), names)  # a model held to no schema may leave fields out when it has nothing to say
            fact = lane_words(str(a.get("fact") or "").strip().rstrip("，,。.！!：:"), names)
            speak = bool(a["speak"]) and bool(call)
            whole = f"{fact}，{call}" if fact else call
            near = now["s"].get("near_me") or {}
            held = hold(now["g"], call, a.get("urgency") == "now", said, len(near.get("enemies") or []) > 1 + len(near.get("allies") or [])) if speak else ""
            speak = speak and not held
            cited = _ids(a.get("cards") or [])  # a model held to no schema may leave the list out
            points = [(lane_words(str(x.get("text") or "").strip(), names), _ids(x.get("cards") or [])) for x in (a.get("brief") or [] if stage else [])][:BRIEF_MAX]
        except (ValueError, KeyError, TypeError, AttributeError):
            return out | {"error": "bad_answer", "message": "模型的回答读不出来" + ("（输出被截断）" if got["stopped"] == "max_tokens" else ""), "raw": got["text"][:RAW_KEPT]}
        _, index = K.digest(game.role or K.GENERAL, game.hero)
        out |= {
            "speak": speak,
            "fact": fact if speak else "",
            "call": call if speak else "",
            "read": lane_words(str(a.get("read", "")).strip(), names),
            "urgency": a.get("urgency") if a.get("urgency") in ("now", "soon", "info") else "info",
            "cards": [K.shown(index[c]) for c in cited if c in index],
            "unknown_cards": [c for c in cited if c not in index],
        }
        if held:
            out |= {"held": held, "unsaid": whole}  # shown small on the page, so that what the coach kept to itself can be seen
        if speak:
            said.append(Said(now["g"], whole, act=call, now=out["urgency"] == "now", cards=tuple(c for c in cited if c in index)))
        if stage:  # a point stands on a card of the guide, or it is not shown: the briefing is what the coaches taught
            kept = [{"text": text, "cards": [K.shown(index[c]) for c in ids if c in index]} for text, ids in points if text and any(c in index for c in ids)]
            out["brief"] = {"stage": stage.key, "name": stage.name, "points": kept, "dropped": sum(bool(text) for text, _ in points) - len(kept), "missing": str(a.get("missing") or "").strip()}
            if kept:
                said.append(Said(now["g"], "\n".join(x["text"] for x in kept), stage.key))
        return out


LANE_WORDS = (  # how a model names a side of the map from the JSON's top and bot, and what the player calls it. The longer first
    (r"上河道", "{top}河道"),
    (r"下河道", "{bot}河道"),
    (r"上半(?:区|图|场)?", "{top}一侧"),
    (r"下半(?:区|图|场)?", "{bot}一侧"),
    (r"(?<!马)上野区?", "{top}野区"),
    (r"下野区?", "{bot}野区"),
    (r"(?<!马)上路", "{top}"),
    (r"(?<![一这])下路", "{bot}"),
)


def lane_words(text: str, names: dict | None) -> str:
    """`text` with the two sides of the map named by their lanes: the player, 2026-12-17: "别说上河道下河道 说对抗路发育路".

    The rules ask the model for it; this holds when it does not listen (deepseek-flash kept writing "上河道" and "下路"
    beside rules that already asked for the lanes' names). Before the game's river monsters are read, which lane is
    which is not known and the text is left as it is."""
    if not names or not names.get("top") or not names.get("bot"):
        return text
    for pattern, word in LANE_WORDS:
        text = re.sub(pattern, word.format(**names), text)
    return text


def alike(a: str, b: str) -> float:
    """How much of the shorter call's wording the two share, by pairs of characters."""
    pa, pb = ({s[i : i + 2] for i in range(len(s) - 1)} for s in (a, b))
    return len(pa & pb) / max(1, min(len(pa), len(pb)))


def hold(g: float, act: str, now: bool, said: list[Said], pressed: bool = False) -> str:
    """Why a call the model made at game time `g` is not said, or "" when it is. `act` is its action, `now` whether it is for this instant, `pressed` whether the player is outnumbered where he stands.

    "repeat": the action is worded like that of a call of the last `REPEAT_S`, whatever fact it is hung on this time.
    "quiet": the last call is not `QUIET_S` old. One call for now breaks that silence; a second on its heels does
    not, since a model that marks every call urgent would otherwise talk without a pause (deepseek-flash marked 8
    of 10 so in a fight), unless he is outnumbered: that call is never kept back for being too soon (a run held
    "一打三，退回中路塔下" for coming 5 s after another urgent call). The rules ask the model for all of this; this is
    what holds when it does not listen."""
    lately = [x for x in said if x.stage is None and 0 <= g - x.g < REPEAT_S]
    if any(alike(x.act or x.call, act) >= ALIKE for x in lately):
        return "repeat"
    return "quiet" if lately and g - lately[-1].g < QUIET_S and not (now and (pressed or not lately[-1].now)) else ""


def _ids(cards) -> list[str]:
    """Card ids as the model wrote them, without brackets and without repeats."""
    return list(dict.fromkeys(str(c).strip().strip("[]") for c in cards))


def _failure(e: Exception, model: str) -> dict:
    """An error from either SDK in the player's words. The two name their errors alike."""
    kind, text = type(e).__name__, str(e)
    who = WHO[provider(model)]
    if kind in ("AuthenticationError", "NoSignIn") or (kind in ("TypeError", "OpenAIError") and ("authentication" in text or "api_key" in text)):
        return {"error": "auth", "message": f"没有可用的 {who} API 登录。{sign_in(model)}"}
    body = getattr(e, "body", None)
    told = " ".join(str(x) for x in (text, getattr(e, "code", ""), getattr(e, "type", ""), *(body.values() if isinstance(body, dict) else ()))).lower()
    if getattr(e, "status_code", None) == 402 or any(w in told for w in ("credit balance", "insufficient_quota", "credit_balance_exhausted", "no credits remaining", "insufficient balance")):  # OpenAI says this with the same 429 as a rate limit; DeepSeek with a 402
        return {"error": "credits", "message": f"{who} API 账户余额用完了，这次没有调用成功。充值之后再试。"}
    if kind == "RateLimitError":
        return {"error": "rate_limit", "message": "调用太频繁，被限流了。把间隔调大一点。"}
    if kind == "APITimeoutError":
        return {"error": "timeout", "message": f"模型 {TIMEOUT_S:.0f} 秒内没有答复。"}
    if kind == "APIConnectionError":
        return {"error": "network", "message": f"连不上 {who} API，检查网络。"}
    if hasattr(e, "status_code"):
        return {"error": "api", "message": f"{who} API 返回错误 {e.status_code}：{text[:200]}"}
    return {"error": "internal", "message": f"{kind}: {text[:200]}"}
